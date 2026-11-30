import test from 'node:test';
import assert from 'node:assert/strict';
import {fileURLToPath} from 'node:url';
import {Hand} from '../.reference/room/src/poker.js';
import {seededRandom} from '../.reference/room/bots/random.js';
import {legalAction} from '../live-policy.mjs';
import {createV6Player} from '../v6-player.mjs';
const checkpoint=process.env.V6_TEST_CHECKPOINT??fileURLToPath(new URL('../models/deepcfr-v6/smoke/policy.pt',import.meta.url));

test('V6 worker uses only the private observation and preserves legal actions', {timeout:30000},async t=>{
  const player=await createV6Player({checkpoint});
  t.after(()=>player.close());
  for(const button of [0,1]){
    const hand=new Hand({stacks:[2000,18000],button});
    if(player.identity.policy_streets){
      const reserve=await player.decide(hand.observation(hand.actor),'street-reserve');
      assert.equal(reserve.mode,'v5-reserve');
      while(hand.street!=='river')hand.act(hand.actor,{kind:hand.legal().check?'check':'call'});
    }
    const state=hand.observation(hand.actor);
    const changed=structuredClone(state);changed.opponent.cards=['As','Ah'];
    player.setRandom(seededRandom('v6-private-'+button));const a=await player.decide(state,'private-check');
    player.setRandom(seededRandom('v6-private-'+button));const b=await player.decide(changed,'private-check');
    assert.deepEqual(a.action,b.action);assert.ok(legalAction(a.action,state.legal));
    assert.match(a.mode,/^deep-cfr-v6/);
  }
});

test('V6 explicitly reserves the frozen V5 below its trained depths', {timeout:30000},async t=>{
  const player=await createV6Player({checkpoint});
  t.after(()=>player.close());
  const hand=new Hand({stack:500}),state=hand.observation(hand.actor);
  const result=await player.decide(state,'reserve-check');
  assert.equal(result.mode,'v5-reserve');assert.ok(legalAction(result.action,state.legal));
});
