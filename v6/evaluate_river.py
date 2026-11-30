"""Bind the river training, tests, paired experiments and preservation evidence in one report."""
import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
read = lambda path: json.loads((ROOT/path).read_text(encoding='utf-8'))
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()

dataset = read('data/sessions/river-cfr-01/manifest.json')
model = read('models/deepcfr-v6/hunl-river-cfr-01/metrics.json')
checks = read('models/v6-river-checks.json')
comparisons = {name: read('models/'+file) for name,file in [
    ('guarded','v6-river-evaluation.json'), ('raw','v6-river-evaluation-raw.json')]}
opponents = {'v5','monteCarlo','pressure','rock'}
checkpoint = 'models/deepcfr-v6/hunl-river-cfr-01/policy.pt'
identity = sha(ROOT/checkpoint)
assert identity == model['checkpoint_sha256'] == checks['checkpoint_sha256']
assert model['session_dataset_sha256'] == dataset['files_sha256']['dataset.npz'] == sha(ROOT/'data/sessions/river-cfr-01/dataset.npz')
assert checks['all_passed']
for comparison in comparisons.values():
    assert comparison['candidate']['checkpoint_sha256'] == identity
    assert set(comparison['fixed']) == set(comparison['elimination']) == opponents
    assert comparison['opponentInstancesIsolated']
assert comparisons['guarded']['seed'] == comparisons['raw']['seed']
for opponent in opponents:
    assert comparisons['guarded']['fixed'][opponent]['pairBb']['v5'] == comparisons['raw']['fixed'][opponent]['pairBb']['v5']
    assert comparisons['guarded']['elimination'][opponent]['v5'] == comparisons['raw']['elimination'][opponent]['v5']

book = ROOT/'data/preflop/hu-ranges.json'
book_manifest = read('data/preflop/hu-ranges-manifest.json')
assert sha(book) == book_manifest['range_book_sha256']
frozen = ROOT.parent/'versions/v5-frozen-20261108'
manifest = json.loads((frozen/'FROZEN_V5.json').read_text())
archive_valid = all(sha(frozen/name) == expected for name,expected in manifest['files'].items())
source_valid = all(sha(ROOT.parent/name) == manifest['files'][name] for name in ['live-bot.mjs','blueprint-runtime.mjs','range-ev-policy.mjs'])
live = json.loads((ROOT.parent/'.runtime/status.json').read_text())
quality = dataset['quality']; results = {}
for name,comparison in comparisons.items():
    wins = {version: sum(r[version]['wins'] for r in comparison['elimination'].values()) for version in ['v5','v6']}
    fixed = {opponent: value['improvementBbPer100'] for opponent,value in comparison['fixed'].items()}
    matched = {opponent: {version: value[version] for version in ['v5','v6']} for opponent,value in comparison['elimination'].items()}
    results[name] = {'paired_hands_per_version':comparison['hands'],'matches_per_version':comparison['matches'],
                     'seed':comparison['seed'],'wins':wins,'by_opponent_matches':matched,'fixed_improvements_bb100':fixed,
                     'retains_v5_ev_guard_on_river':comparison['candidate']['retains_v5_ev_guard'],
                     'all_fixed_lower95ci_positive':all(r['approximate95CI'][0]>0 for r in fixed.values()),
                     'all_match_win_counts_better':all(r['v6']['wins']>r['v5']['wins'] and r['v6']['censored']==0 for r in matched.values()),
                     'max_decision_ms':max(value['decisionMs']['v6'] for value in comparison['elimination'].values())}
report = {'schema':'v6-river-experiment-v1','at':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'checkpoint':checkpoint,'checkpoint_sha256':identity,'training_method':model['training_method'],
          'policy_streets':['river'],'other_streets':'frozen V5','feature_schema':dataset['feature_schema'],'input_size':dataset['input_size'],
          'teacher_roots':len(quality),'training_rows':dataset['training_rows'],'validation_rows':dataset['validation_rows'],
          'mean_teacher_exploitability_bb':sum(r['exploitability_chips']/100 for r in quality)/len(quality),
          'max_teacher_gap_fraction_of_pot':max(r['exploitability_chips']/r['root_pot'] for r in quality),
          'initial_validation':model['initial_validation']['overall'],'final_validation':model['final_validation']['overall'],
          'checks':checks,'comparisons':results,
          'preservation':{'archive_hashes_match':archive_valid,'playing_v5_source_unchanged':source_valid,
                          'pid':live['pid'],'connected':live['connected'],'model':live['model'],'started_at':live['startedAt']},
          'source_sha256':{name:sha(ROOT/name) for name in ['river_solver.py','room_game.py','tools/label-rivers.py',
                           'train_sessions.py','tools/serve-v6.py','v6-player.mjs','tools/bench-v6.mjs']},
          'range_book_sha256':sha(book),'dataset_sha256':dataset['files_sha256']['dataset.npz'],
          'independent_release_test':False,'private_lab_trial_ready':False,'live_deployment_performed':False,
          'full_nlhe_gto_certified':False,'safe_continual_resolving':False,
          'limitations':dataset['limitations']}
assert archive_valid and source_valid
(ROOT/'models/v6-river-report.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'preservation':report['preservation'],'comparisons':results},indent=2))
