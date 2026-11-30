import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { Hand } from '../.reference/room/src/poker.js';
import { legalAction, handFeatures, fallback, preflop } from '../live-policy.mjs';

test('live action guard enforces exact chip limits and passive legality',()=>{
  const legal={fold:true,check:false,call:100,raiseTo:{min:300,max:10000}};
  for(const action of [{kind:'fold'},{kind:'call'},{kind:'raise_to',amount:300}])assert.ok(legalAction(action,legal));
  for(const action of [{kind:'check'},{kind:'raise_to',amount:299},{kind:'raise_to',amount:10001},{kind:'raise_to',amount:300.5}])assert.ok(!legalAction(action,legal));
});

test('live hand features match the audited training features',()=>{
  const board=['As','7d','2c','Jh','9s'];
  const expected=JSON.parse(fs.readFileSync(new URL('../data/gto/river-expanded/river-dry/hand-features.json',import.meta.url)));
  assert.deepEqual(handFeatures(board),expected);
});

test('unsupported preflop depths produce a legal explicit fallback',()=>{
  const hand=new Hand({stack:5000});
  const state=hand.observation(hand.actor), result=preflop(state);
  assert.equal(result.mode,'monte-carlo-fallback');assert.ok(legalAction(result.action,state.legal));
  assert.ok(legalAction(fallback(state,'test').action,state.legal));
});

test('real v3 worker handles both seats, off-tree raises and changed stacks', {timeout:60000},async t=>{
  const worker=spawn(fileURLToPath(new URL('../.venv/Scripts/python.exe',import.meta.url)),['-u','live_policy.py'],{
    cwd:new URL('../',import.meta.url),windowsHide:true,stdio:['pipe','pipe','pipe']});
  t.after(()=>worker.kill());
  const waiting=new Map();let readyResolve,readyReject,serial=0,maxMs=0,decisions=0;
  const ready=new Promise((resolve,reject)=>{readyResolve=resolve;readyReject=reject;});
  worker.on('error',readyReject);worker.stderr.on('data',()=>{});
  createInterface({input:worker.stdout}).on('line',line=>{const m=JSON.parse(line);if(m.ready)readyResolve();else waiting.get(m.id)?.(m);});
  await ready;
  async function decide(hand){
    const id=++serial,state=hand.observation(hand.actor),start=Date.now();
    const response=new Promise(resolve=>waiting.set(id,resolve));
    worker.stdin.write(JSON.stringify({id,state,features:handFeatures(state.board)})+'\n');
    const result=await response;waiting.delete(id);
    assert.equal(result.error,undefined);assert.ok(legalAction(result.action,state.legal));
    maxMs=Math.max(maxMs,Date.now()-start);decisions++;return result;
  }
  for(const button of [0,1]){
    const hand=new Hand({button});
    hand.act(hand.actor,{kind:'raise_to',amount:300});hand.act(hand.actor,{kind:'call'});
    await decide(hand);hand.act(hand.actor,{kind:'check'});await decide(hand);
    hand.act(hand.actor,{kind:'raise_to',amount:370});
    assert.equal((await decide(hand)).projected_actions,true);
    hand.act(hand.actor,{kind:'call'});await decide(hand);
  }
  const unequal=new Hand({stacks:[12500,7500]});
  unequal.act(unequal.actor,{kind:'raise_to',amount:300});unequal.act(unequal.actor,{kind:'call'});
  assert.equal((await decide(unequal)).extrapolated_context,true);
  assert.ok(maxMs<6500,`Inference took ${maxMs} ms`);
  console.log(`Live inference: ${decisions} decisions, maximum ${maxMs} ms`);
});
