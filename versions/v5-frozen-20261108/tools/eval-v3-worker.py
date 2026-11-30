"""Frozen, deterministic offline wrapper for the already deployed v3 policy."""
import json
import random
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from live_policy import LivePolicy

policy=LivePolicy()
print(json.dumps({'ready':True}),flush=True)
for line in sys.stdin:
    message=json.loads(line);random.seed(message['seed'])
    try:result=policy.decide(message['state'],message['features'])
    except Exception as error:result={'error':str(error)}
    print(json.dumps({'id':message['id'],**result}),flush=True)
