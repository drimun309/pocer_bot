"""OpenSpiel Deep CFR with legal-policy normalization, progress, and resumable buffers."""
import json
import time
from pathlib import Path

import numpy as np
import torch
from open_spiel.python.pytorch import deep_cfr
from street_replay import StreetReplay


class Solver(deep_cfr.DeepCFRSolver):
    def _get_buffer_init(self, capacity, data):
        return StreetReplay(capacity) if getattr(self._game, 'balanced_replay', False) else super()._get_buffer_init(capacity, data)

    def _traverse_game_tree(self, state, player):
        # Whole decks are independent external chance samples; future cards never enter features.
        if getattr(state, 'sampled_deal_root', False):
            state = state.sample()
        return super()._traverse_game_tree(state, player)

    def action_probabilities(self, state, player_id=None):
        probabilities = super().action_probabilities(state, player_id)
        mass = sum(probabilities.values())
        if not np.isfinite(mass) or mass <= 0:
            return {a: 1 / len(probabilities) for a in probabilities}
        return {a: float(p / mass) for a, p in probabilities.items()}

    def train_iterations(self, count, progress, save_every=10, checkpoint=None):
        started = time.perf_counter()
        for step in range(count):
            losses = []
            for player in range(self._num_players):
                for _ in range(self._num_traversals):
                    self._traverse_game_tree(self._root_node, player)
                if self._reinitialize_advantage_networks:
                    self._reinitialize_advantage_network(player)
                losses.append(self._learn_advantage_network(player) if self._advantage_memories[player] is not None else None)
            self._iteration += 1
            if step == 0 or (step + 1) % save_every == 0 or step + 1 == count:
                record = {'iteration': self._iteration - 1, 'advantage_losses': losses,
                          'advantage_rows': [len(b) if b is not None else 0 for b in self._advantage_memories],
                          'strategy_rows': len(self._strategy_memories), 'elapsed_seconds': time.perf_counter() - started}
                print(json.dumps(record), flush=True)
                Path(progress).write_text(json.dumps(record, indent=2) + '\n', encoding='utf-8')
                if checkpoint:
                    self.save_resume(checkpoint)
        loss = self._learn_strategy_network()
        if checkpoint: self.save_resume(checkpoint)
        return loss

    def save_resume(self, path):
        def memory(buffer):
            if buffer is None:
                return None
            if isinstance(buffer, StreetReplay):
                return {'capacity': int(buffer.capacity), 'strata': [memory(b) for b in buffer.buffers]}
            return {'capacity': int(buffer.capacity), 'add_calls': int(buffer.add_calls),
                    'fields': {name: torch.from_numpy(np.asarray(value)[:len(buffer)].copy())
                               for name, value in buffer.experience._asdict().items()}}
        rng = np.random.get_state()
        payload = {'iteration': self._iteration, 'policy': self._policy_network.state_dict(),
                   'advantage': [n.state_dict() for n in self._advantage_networks],
                   'policy_optimizer': self._optimizer_policy.state_dict(),
                   'advantage_optimizers': [o.state_dict() for o in self._optimizer_advantages],
                   'advantage_memories': [memory(b) for b in self._advantage_memories],
                   'strategy_memory': memory(self._strategy_memories),
                   'np_rng': [rng[0], torch.from_numpy(rng[1].astype(np.int64)), rng[2], rng[3], rng[4]],
                   'torch_rng': torch.get_rng_state(),
                   'game_rng': self._game.rng.bit_generator.state if hasattr(self._game, 'rng') else None}
        target = Path(path); temporary = target.with_suffix('.pending.pt')
        torch.save(payload, temporary); temporary.replace(target)

    def load_resume(self, path):
        payload = torch.load(path, map_location='cpu', weights_only=True)
        self._iteration = payload['iteration']
        self._policy_network.load_state_dict(payload['policy'])
        self._optimizer_policy.load_state_dict(payload['policy_optimizer'])
        for i in range(self._num_players):
            self._advantage_networks[i].load_state_dict(payload['advantage'][i])
            self._optimizer_advantages[i].load_state_dict(payload['advantage_optimizers'][i])
        def restore(value, kind):
            if value is None:
                return None
            if 'strata' in value:
                buffer = StreetReplay(value['capacity']); buffer.buffers = [restore(v, kind) for v in value['strata']]
                return buffer
            arrays = {name: tensor.numpy().copy() for name, tensor in value['fields'].items()}
            sample = kind(**{name: array[0] for name, array in arrays.items()})
            buffer = deep_cfr.ReservoirBuffer.init(value['capacity'], sample)
            for name, array in arrays.items(): getattr(buffer.experience, name)[:len(array)] = array
            buffer.add_calls = np.array(value['add_calls'])
            return buffer
        self._advantage_memories = [restore(v, deep_cfr.AdvantageMemory) for v in payload['advantage_memories']]
        self._strategy_memories = restore(payload['strategy_memory'], deep_cfr.StrategyMemory)
        rng = payload['np_rng']
        np.random.set_state((rng[0], rng[1].numpy().astype(np.uint32), rng[2], rng[3], rng[4]))
        torch.set_rng_state(payload['torch_rng'])
        if hasattr(self._game, 'rng') and payload.get('game_rng'):
            self._game.rng.bit_generator.state = payload['game_rng']
