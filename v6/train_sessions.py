"""Offline supervision of a copy of the V6 policy from a frozen labelled dataset."""
import argparse
import copy
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from open_spiel.python.pytorch.deep_cfr import MLP

ROOT = Path(__file__).resolve().parent


def masked_probabilities(model, x, legal):
    probability = model(x) * legal
    return probability / probability.sum(-1, keepdim=True).clamp_min(1e-12)


def loss(model, x, y, legal):
    return -(y * masked_probabilities(model, x, legal).clamp_min(1e-9).log()).sum(-1)


def measure(model, x, y, legal, street):
    model.eval()
    with torch.inference_mode():
        prediction = torch.cat([masked_probabilities(model, a, b) for a, b in zip(x.split(1024), legal.split(1024))])
        ce = -(y * prediction.clamp_min(1e-9).log()).sum(-1)
        entropy = -(y * y.clamp_min(1e-9).log()).sum(-1)
        agreement = prediction.argmax(-1) == y.argmax(-1)
        def summarize(mask):
            return {'rows': int(mask.sum()), 'cross_entropy': float(ce[mask].mean()),
                    'teacher_kl': float((ce - entropy)[mask].mean()), 'top_action_agreement': float(agreement[mask].float().mean())}
        return {'overall': summarize(torch.ones(len(x), dtype=torch.bool)),
                'by_street': {name: summarize(street == i) for i, name in enumerate(['preflop', 'flop', 'turn', 'river']) if (street == i).any()}}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True)
    p.add_argument('--init', default='models/deepcfr-v6/hunl-balanced-all/policy.pt')
    p.add_argument('--name', default='hunl-session-v5')
    p.add_argument('--epochs', type=int, default=80)
    p.add_argument('--patience', type=int, default=8)
    p.add_argument('--batch', type=int, default=256)
    p.add_argument('--seed', type=int, default=20261108)
    args = p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(args.seed)
    dataset = Path(args.dataset).resolve(); manifest = json.loads(dataset.with_name('manifest.json').read_text())
    if hashlib.sha256(dataset.read_bytes()).hexdigest() != manifest['files_sha256'][dataset.name]:
        raise ValueError('Session dataset checksum mismatch')
    arrays = np.load(dataset, allow_pickle=False)
    train = arrays['split'] == 0; validation = arrays['split'] == 1
    if set(arrays['match_id'][train]) & set(arrays['match_id'][validation]):
        raise ValueError('Match leakage between training and validation')
    x = torch.from_numpy(arrays['x']); y = torch.from_numpy(arrays['y']); legal = torch.from_numpy(arrays['legal'])
    street = torch.from_numpy(arrays['street'].astype(np.int64))
    if not np.isfinite(arrays['x']).all() or not np.allclose(arrays['y'].sum(-1), 1) or (arrays['y'][~arrays['legal']] != 0).any():
        raise ValueError('Invalid features/targets')
    init = (ROOT / args.init).resolve()
    original = torch.load(init, map_location='cpu', weights_only=True)
    if original['input_size'] > x.shape[1] or original['num_actions'] != y.shape[1]:
        raise ValueError('Incompatible source model')
    width = original['args']['width']
    model = MLP(x.shape[1], [width, width], y.shape[1], torch.nn.Softmax(-1))
    transferred = model.state_dict()
    for name, value in original['state_dict'].items():
        if value.shape == transferred[name].shape:
            transferred[name] = value
        elif value.ndim == 2 and value.shape[1] == original['input_size'] and transferred[name].shape[1] == x.shape[1]:
            transferred[name].zero_(); transferred[name][:, :value.shape[1]] = value
        else:
            raise ValueError('Unsupported source model transfer')
    model.load_state_dict(transferred)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    train_ids = torch.from_numpy(np.flatnonzero(train)); val_ids = torch.from_numpy(np.flatnonzero(validation))
    stats = lambda ids: measure(model, x[ids], y[ids], legal[ids], street[ids])
    initial = stats(val_ids); best = copy.deepcopy(model.state_dict()); best_score = initial['overall']['cross_entropy']
    out = ROOT / 'models/deepcfr-v6' / args.name
    out.mkdir(parents=True, exist_ok=False)
    history, best_epoch, stale = [], 0, 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for indices in train_ids[torch.randperm(len(train_ids))].split(args.batch):
            optimizer.zero_grad(); value = loss(model, x[indices], y[indices], legal[indices]).mean()
            value.backward(); optimizer.step()
        current = stats(val_ids)
        improved = current['overall']['cross_entropy'] < best_score - 1e-4
        if improved:
            best_score = current['overall']['cross_entropy']; best = copy.deepcopy(model.state_dict()); best_epoch = epoch; stale = 0
        else:
            stale += 1
        record = {'epoch': epoch, 'validation': current, 'best_epoch': best_epoch, 'elapsed_seconds': time.perf_counter() - started}
        history.append(record)
        (out / 'progress.json').write_text(json.dumps(record, indent=2) + '\n')
        if epoch == 1 or epoch % 10 == 0 or stale >= args.patience:
            print(json.dumps(record), flush=True)
        if stale >= args.patience:
            break
    model.load_state_dict(best)
    method = 'supervised-river-cfr-plus' if manifest.get('feature_schema') else 'supervised-v5-session-finetune'
    checkpoint = {**original, 'state_dict': model.state_dict(), 'training_method': method,
                  'input_size': x.shape[1], 'feature_schema': manifest.get('feature_schema'),
                  'policy_streets': manifest.get('policy_streets'),
                  'gto_certified': False, 'session_best_epoch': best_epoch,
                  'session_dataset_sha256': manifest['files_sha256'][dataset.name]}
    torch.save(checkpoint, out / 'policy.pt')
    report = {'schema': original['schema'], 'game': 'hunl', 'args': original['args'], 'iteration': original['iteration'],
              'training_method': checkpoint['training_method'], 'session_training_args': vars(args),
              'feature_schema': checkpoint['feature_schema'], 'policy_streets': checkpoint['policy_streets'],
              'checkpoint_sha256': hashlib.sha256((out / 'policy.pt').read_bytes()).hexdigest(),
              'initial_checkpoint': str(init), 'initial_checkpoint_sha256': hashlib.sha256(init.read_bytes()).hexdigest(),
              'dataset_manifest': str(dataset.with_name('manifest.json')), 'session_dataset_sha256': manifest['files_sha256'][dataset.name],
              'initial_validation': initial, 'final_validation': stats(val_ids), 'final_training': stats(train_ids),
              'best_epoch': best_epoch, 'epochs_run': len(history), 'elapsed_seconds': time.perf_counter() - started,
              'full_nlhe_gto_certified': False, 'live_deployment_performed': False,
              'evaluation': 'Validation measures imitation of dataset targets only. Poker strength needs new independent paired engine matches.'}
    (out / 'metrics.json').write_text(json.dumps(report, indent=2) + '\n')
    (out / 'learning-curve.json').write_text(json.dumps(history, indent=2) + '\n')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
