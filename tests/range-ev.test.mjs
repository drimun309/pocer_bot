import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { createBlueprintPlayer } from '../blueprint-runtime.mjs';
import { rangeActionValues, createRangeEvPlayer } from '../range-ev-policy.mjs';
import { Hand } from '../.reference/room/src/poker.js';
import { seededRandom } from '../.reference/room/bots/random.js';
import { legalAction } from '../live-policy.mjs';

test('range EV accounts for the actual call price and never reads opponent cards', () => {
  const hand=new Hand();hand.act(hand.actor,{kind:'raise_to',amount:300});
  const state=hand.observation(hand.actor),actions=[{kind:'fold'},{kind:'call'}];
  const a=rangeActionValues(state,actions,{samples:64,random:seededRandom('range-no-peek')});
  const other=structuredClone(state);other.opponent.cards=['As','Ah'];
  const b=rangeActionValues(other,actions,{samples:64,random:seededRandom('range-no-peek')});
  assert.deepEqual(a,b);
  assert.equal(a.values[0].ev,0);
  assert.ok(Math.abs(a.values[1].ev-(a.equity*(state.pot+state.legal.call)-state.legal.call))<1e-9);
  assert.ok(a.effectiveSamples>0&&a.effectiveSamples<=64+1e-9);
});

test('uncalled chips do not inflate the expected loss of an effective shove', () => {
  const hand=new Hand({stacks:[10000,2000]});
  const result=rangeActionValues(hand.observation(hand.actor),[{kind:'raise_to',amount:2000},{kind:'raise_to',amount:10000}],
    {samples:64,random:seededRandom('effective-cap')});
  assert.equal(result.values[0].ev,result.values[1].ev);
});

test('candidate completes carried-stack hands with legal actions and valid estimates', async () => {
  const player=await createRangeEvPlayer({samples:64,random:seededRandom('candidate-legality')});
  const hand=new Hand({stacks:[3700,16300]});let steps=0;
  while(hand.status!=='finished'){
    assert.ok(++steps<200);
    if(hand.status==='runout'){hand.advanceRunout();continue;}
    const state=hand.observation(hand.actor),answer=await player.decide(state,'candidate-legality');
    assert.ok(legalAction(answer.action,state.legal));
    assert.ok(Number.isFinite(answer.evGuard.evBb));
    hand.act(hand.actor,answer.action);hand.assertInvariant();
  }
});

test('the recorded 43s river bluff is rejected without access to the revealed opponent hand', async () => {
  const state=JSON.parse(fs.readFileSync(new URL('./fixtures/observed-43s-river.json',import.meta.url),'utf8'));
  assert.equal(state.opponent.cards,undefined);
  const probe=await createBlueprintPlayer({policy:'student',shortstack:true,preflopRanges:true,random:()=>0.5});
  const options=(await probe.decide(state,'observed-river-probe')).blueprintOptions;
  const index=options.findIndex(o=>o.toAmount===7143&&o.prob>0);
  assert.ok(index>=0);
  const draw=options.slice(0,index).reduce((sum,o)=>sum+o.prob,0)+options[index].prob/2;
  const baseline=await createBlueprintPlayer({policy:'student',shortstack:true,preflopRanges:true,random:()=>draw});
  const candidate=await createRangeEvPlayer({random:()=>draw,samples:256});
  assert.deepEqual((await baseline.decide(state,'observed-river')).action,{kind:'raise_to',amount:7143});
  const decision=await candidate.decide(state,'observed-river');
  assert.equal(decision.action.kind,'fold');assert.equal(decision.evGuard.changed,true);
});
