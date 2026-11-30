"""Auditable research/release gates; a weak new model never replaces the playing V5."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
read = lambda p: json.loads((ROOT / p).read_text(encoding='utf-8'))
digest = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()

p = argparse.ArgumentParser()
p.add_argument('--comparison', default='models/v6-independent-balanced.json')
p.add_argument('--model', default='models/deepcfr-v6/hunl-balanced-all')
args = p.parse_args()
comparison = read(args.comparison); model = read(args.model + '/metrics.json')
checks = read('models/v6-checks.json'); kuhn = read('models/deepcfr-v6/kuhn/metrics.json')
leduc = read('models/deepcfr-v6/leduc/metrics.json'); engine = read('models/v6-engine-parity.json')
evaluator = read('models/v6-evaluator-parity.json')
frozen = ROOT.parent / 'versions/v5-frozen-20261108'; manifest = json.loads((frozen / 'FROZEN_V5.json').read_text())
archive_valid = all(digest(frozen / name) == expected for name, expected in manifest['files'].items())
live = json.loads((ROOT.parent / '.runtime/status.json').read_text())
live_source_valid = all(digest(ROOT.parent / name) == manifest['files'][name]
                        for name in ['live-bot.mjs', 'blueprint-runtime.mjs', 'range-ev-policy.mjs'])
identity_valid = model['checkpoint_sha256'] == digest(ROOT / args.model / 'policy.pt') == comparison['candidate']['checkpoint_sha256']
toy_valid = kuhn['deep_cfr_exploitability'] < 0.05 and leduc['deep_cfr_exploitability'] < leduc['uniform_exploitability'] * 0.25
input_valid = engine['all_states_identical'] and evaluator['all_scores_identical'] and checks['all_passed']
comparison_valid = comparison.get('opponentInstancesIsolated') is True and 'independent' in comparison['seed']
fixed = {name: value['improvementBbPer100'] for name, value in comparison['fixed'].items()}
matches = {name: {k: value[k] for k in ['v5', 'v6']} for name, value in comparison['elimination'].items()}
strength_valid = bool(fixed and matches) and all(r['approximate95CI'][0] > 0 for r in fixed.values())
strength_valid = strength_valid and all(r['v6']['wins'] > r['v5']['wins'] and not r['v6']['censored'] for r in matches.values())
gate = archive_valid and live_source_valid and identity_valid and toy_valid and input_valid and comparison_valid and strength_valid
report = {'schema': 'v6-research-release', 'frozen_v5': str(frozen),
          'checkpoint': args.model + '/policy.pt',
          'preservation': {'archive_hashes_match': archive_valid, 'playing_v5_source_unchanged': live_source_valid,
                           'v5_pid': live['pid'], 'v5_connected': live['connected'], 'v5_model': live['model']},
          'toy_games': {'kuhn_exploitability': kuhn['deep_cfr_exploitability'],
                        'leduc_exploitability': leduc['deep_cfr_exploitability'], 'correctness_gate_passed': toy_valid},
          'engine_parity': engine, 'evaluator_parity': evaluator, 'checks': checks,
          'training': {'initial20_40': read('models/deepcfr-v6/hunl-20-40/metrics.json'),
                       'expanded': read('models/deepcfr-v6/hunl-all-depths/metrics.json'), 'candidate': model},
          'comparison_file': args.comparison, 'comparison_valid': comparison_valid, 'fixed_improvements_bb_per100': fixed,
          'elimination_matches': matches, 'strength_gate_passed': strength_valid,
          'private_lab_trial_ready': bool(gate), 'live_deployment_performed': False, 'full_nlhe_gto_certified': False,
          'source_sha256': {name: digest(ROOT / name) for name in ['room_game.py','deep_cfr_v6.py','street_replay.py',
                                                                   'train_v6.py','v6-player.mjs','range-ev-policy.mjs','tools/serve-v6.py','live-bot.mjs']}}
(ROOT / 'models/v6-release.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
print(json.dumps({'preservation': report['preservation'], 'toy_games': report['toy_games'],
                  'fixed': fixed, 'matches': matches, 'private_lab_trial_ready': bool(gate)}, indent=2))
