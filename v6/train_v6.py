"""Train genuine Deep CFR policies in an isolated environment; never connects to the live room."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import pyspiel
from open_spiel.python import policy
from open_spiel.python.algorithms import cfr, exploitability, expected_game_score
from deep_cfr_v6 import Solver

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--game', choices=['kuhn', 'leduc', 'hunl'], default='kuhn')
    p.add_argument('--iterations', type=int, default=100)
    p.add_argument('--traversals', type=int, default=128)
    p.add_argument('--advantage-steps', type=int, default=200)
    p.add_argument('--policy-steps', type=int, default=2500)
    p.add_argument('--capacity', type=int, default=50000)
    p.add_argument('--width', type=int, default=64)
    p.add_argument('--depths', type=int, nargs='+', default=[20, 40])
    p.add_argument('--seed', type=int, default=20261108)
    p.add_argument('--name', default=None)
    p.add_argument('--resume', default=None)
    p.add_argument('--history-limit', type=int, default=512)
    p.add_argument('--balanced-replay', action='store_true')
    args = p.parse_args()
    if min(args.iterations, args.traversals, args.advantage_steps, args.policy_steps, args.capacity, args.width) < 1:
        p.error('Training counts must be positive')
    torch.set_num_threads(2); torch.manual_seed(args.seed); np.random.seed(args.seed)
    if args.game == 'hunl':
        from room_game import NoLimitGame
        game = NoLimitGame(args.depths, seed=args.seed, history_limit=args.history_limit, balanced_replay=args.balanced_replay)
    else:
        game = pyspiel.load_game(args.game + '_poker')
    out = ROOT / 'models/deepcfr-v6' / (args.name or args.game); out.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    solver = Solver(game, policy_network_layers=(args.width, args.width), advantage_network_layers=(args.width, args.width),
                    num_iterations=args.iterations, num_traversals=args.traversals, learning_rate=0.001,
                    batch_size_advantage=256, batch_size_strategy=256, memory_capacity=args.capacity,
                    policy_network_train_steps=args.policy_steps, advantage_network_train_steps=args.advantage_steps,
                    reinitialize_advantage_networks=True, device='cpu', seed=args.seed)
    if args.resume:
        solver.load_resume(args.resume)
    uniform = None if args.game == 'hunl' else exploitability.exploitability(game, policy.UniformRandomPolicy(game))
    loss = solver.train_iterations(args.iterations, out / 'progress.json', checkpoint=out / 'resume.pt')
    checkpoint = {'schema': 'deep-cfr-v6-average-policy', 'game': args.game, 'args': vars(args),
                  'iteration': solver._iteration - 1, 'input_size': solver._embedding_size,
                  'num_actions': solver._num_actions, 'state_dict': solver._policy_network.state_dict(),
                  'open_spiel': '2.0.2', 'gto_certified': False}
    path = out / 'policy.pt'; torch.save(checkpoint, path)
    report = {'schema': checkpoint['schema'], 'game': args.game, 'args': vars(args),
              'iteration': checkpoint['iteration'], 'policy_loss': loss, 'elapsed_seconds': time.perf_counter() - started,
              'checkpoint_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
              'average_strategy_rows': len(solver.strategy_buffer),
              'advantage_rows': [len(b) if b is not None else 0 for b in solver.advantage_buffers], 'full_nlhe_gto_certified': False}
    if args.game != 'hunl':
        average = policy.tabular_policy_from_callable(game, solver.action_probabilities)
        baseline = cfr.CFRSolver(game)
        for _ in range(1000):
            baseline.evaluate_and_update_policy()
        score = expected_game_score.policy_value(game.new_initial_state(), [average, average])
        measured = float(exploitability.exploitability(game, average))
        report.update(uniform_exploitability=uniform, deep_cfr_exploitability=measured,
                      tabular_cfr_exploitability=exploitability.exploitability(game, baseline.average_policy()),
                      self_play_value=score.tolist(), improved_over_uniform=bool(measured < uniform * 0.5))
        if args.game == 'kuhn':
            report['known_value_player0'] = -1 / 18
    else:
        report['evaluation'] = 'Poker strength must be measured on independent engine matches before any deployment.'
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
