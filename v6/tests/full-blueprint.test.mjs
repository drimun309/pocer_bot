import test from 'node:test';
import assert from 'node:assert/strict';
import { loadFullBlueprint,createBlueprintPlayer } from '../blueprint-runtime.mjs';
import { Hand } from '../.reference/room/src/poker.js';
import { seededRandom } from '../.reference/room/bots/random.js';
import { legalAction } from '../live-policy.mjs';

test('postflop buckets preserve card order and suit isomorphism',async()=>{
  const {buckets}=await loadFullBlueprint();
  for(const board of [[9,22,40],[9,22,40,3],[9,22,40,3,48]]){
    const hole=[4,51],expected=buckets.bucket(hole,board);
    assert.equal(buckets.bucket([...hole].reverse(),[...board].reverse()),expected);
    for(const perm of [[1,0,2,3],[3,2,1,0],[2,3,0,1]]){
      const change=c=>(c&~3)|perm[c&3];
      assert.equal(buckets.bucket(hole.map(change),board.map(change)),expected);
    }
  }
});

test('v4 decisions do not depend on actual opponent hole cards',async()=>{
  const hand=new Hand();hand.act(hand.actor,{kind:'raise_to',amount:350});hand.act(hand.actor,{kind:'call'});
  const state=hand.observation(hand.actor),other=structuredClone(state);other.opponent.cards=['As','Ah'];
  const a=await createBlueprintPlayer({policy:'student',shortstack:true,random:seededRandom('no-peek-v4')});
  const b=await createBlueprintPlayer({policy:'student',shortstack:true,random:seededRandom('no-peek-v4')});
  const ra=await a.decide(state,'hidden-test'),rb=await b.decide(other,'hidden-test');
  assert.deepEqual(ra.action,rb.action);assert.ok(legalAction(ra.action,state.legal));
});

test('shortstack CFR is applied only to its actual shove/fold subgame',async()=>{
  const player=await createBlueprintPlayer({policy:'student',shortstack:true,random:seededRandom('short-v4')});
  const hand=new Hand({stack:1000});
  assert.equal((await player.decide(hand.observation(hand.actor),'short')).mode,'shortstack-cfr-v4');
  hand.act(hand.actor,{kind:'raise_to',amount:300});
  const bb=await player.decide(hand.observation(hand.actor),'short');
  assert.notEqual(bb.mode,'shortstack-cfr-v4');assert.ok(legalAction(bb.action,hand.legal()));
});
