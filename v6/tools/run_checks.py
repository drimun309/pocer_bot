"""Record the actual Python and Node test results for a specific offline candidate."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--out', default='models/v6-checks.json')
args = p.parse_args()
suite = unittest.TestSuite([unittest.defaultTestLoader.discover(str(ROOT / 'tests'), pattern=pattern)
                            for pattern in ['test_v6.py', 'test_sessions.py', 'test_river.py']])
result = unittest.TextTestRunner(verbosity=2).run(suite)
env = {**os.environ, 'V6_TEST_CHECKPOINT': str((ROOT / args.checkpoint).resolve())}
node = subprocess.run(['node', '--test', '--test-reporter=tap', 'tests/v6-worker.test.mjs', 'tests/v6-client.test.mjs'], cwd=ROOT,
                      env=env, capture_output=True, text=True, encoding='utf-8')
print(node.stdout); print(node.stderr, file=sys.stderr)
tests = re.search(r'# tests (\d+)', node.stdout)
report = {'schema': 'v6-actual-checks', 'checkpoint': args.checkpoint,
          'checkpoint_sha256': hashlib.sha256((ROOT / args.checkpoint).read_bytes()).hexdigest(),
          'python_tests': result.testsRun, 'python_passed': result.wasSuccessful(),
          'node_tests': int(tests.group(1)) if tests else None, 'node_passed': node.returncode == 0,
          'all_passed': result.wasSuccessful() and node.returncode == 0}
(ROOT / args.out).write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
if not report['all_passed']: sys.exit(1)
