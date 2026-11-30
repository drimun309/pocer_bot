"""Offline JSONL inference worker. It has no WebSocket client and never reads bot credentials."""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
from open_spiel.python.pytorch.deep_cfr import MLP
from room_game import FEATURE_SIZE, NUM_ACTIONS, action_menu, features

torch.set_num_threads(1)
path = Path(sys.argv[1]).resolve()
metadata = json.loads(path.with_name('metrics.json').read_text(encoding='utf-8'))
if hashlib.sha256(path.read_bytes()).hexdigest() != metadata['checkpoint_sha256']:
    raise RuntimeError('V6 checkpoint checksum mismatch')
checkpoint = torch.load(path, map_location='cpu', weights_only=True)
feature_schema = checkpoint.get('feature_schema')
extra = 341 if feature_schema == 'public-river-ranges-v1' else 0
if feature_schema not in [None, 'public-river-ranges-v1']: raise RuntimeError('Unknown V6 feature schema')
history_limit = (checkpoint['input_size'] - 293 - extra) // 4
if checkpoint['schema'] != 'deep-cfr-v6-average-policy' or not 32 <= history_limit <= 512 or checkpoint['input_size'] != 293 + 4 * history_limit + extra or checkpoint['num_actions'] != NUM_ACTIONS:
    raise RuntimeError('Incompatible V6 features/action schema')
width = checkpoint['args']['width']
model = MLP(checkpoint['input_size'], [width, width], NUM_ACTIONS, torch.nn.Softmax(-1))
model.load_state_dict(checkpoint['state_dict']); model.eval()
print(json.dumps({'ready': True, 'model': 'deep-cfr-v6', 'iteration': checkpoint['iteration'],
                  'checkpoint_sha256': metadata['checkpoint_sha256'], 'depths': checkpoint['args']['depths'], 'history_limit': history_limit,
                  'feature_schema': feature_schema, 'policy_streets': checkpoint.get('policy_streets')}), flush=True)
for line in sys.stdin:
    request = json.loads(line)
    try:
        observation = request['state']; menu = action_menu(observation)
        if feature_schema:
            from river_solver import river_features
            vector = river_features(observation, history_limit)
        else:
            vector = features(observation, history_limit)
        with torch.inference_mode():
            raw = model(torch.from_numpy(vector)[None])[0].numpy()
        mass = sum(float(raw[a]) for a in menu)
        if not np.isfinite(mass) or mass <= 0: raise ValueError('Invalid policy mass')
        print(json.dumps({'id': request['id'], 'options': [dict(slot=a, action=action, probability=float(raw[a]) / mass)
                          for a, action in menu.items()]}), flush=True)
    except Exception as error:
        print(json.dumps({'id': request.get('id'), 'error': repr(error)}), flush=True)
