import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { spawn } from 'node:child_process';
import { WebSocketServer } from 'ws';
import { Hand } from '../.reference/room/src/poker.js';
import { legalAction } from '../live-policy.mjs';

for(const [policy,model] of [['v4','full-game-v4'],['v5','range-ev-v5']])
test(`${policy} authenticates, loads the model and submits a legal lab-v1 action`, {timeout:15000},async t=>{
  const server=new WebSocketServer({host:'127.0.0.1',port:0});
  await new Promise(resolve=>server.once('listening',resolve));
  const fakeToken='bot_offline_transport_test_only';
  const hand=new Hand(),state=hand.observation(hand.actor);
  let resolveAction,rejectAction;
  const actionReceived=new Promise((resolve,reject)=>{resolveAction=resolve;rejectAction=reject;});
  server.on('connection',(socket,request)=>{
    assert.equal(request.headers.authorization,'Bearer '+fakeToken);
    socket.on('message',raw=>{
      try{
        const message=JSON.parse(raw);
        if(message.type==='hello'){
          assert.equal(message.protocol,'lab-v1');
          socket.send(JSON.stringify({type:'session.accepted',botId:'offline-v4-test',tableId:'offline-table',seat:0}));
          socket.send(JSON.stringify({type:'action.request',protocol:'lab-v1',tableId:'offline-table',matchId:'offline-match',
            requestId:'offline-request',expiresAt:Date.now()+10000,state}));
        }else if(message.type==='action.submit'){
          assert.equal(message.requestId,'offline-request');assert.ok(legalAction(message.action,state.legal));
          socket.send(JSON.stringify({type:'action.received',requestId:message.requestId}));resolveAction(message);
        }
      }catch(error){rejectAction(error);}
    });
  });
  const child=spawn(process.execPath,['live-bot.mjs'],{cwd:new URL('../',import.meta.url),windowsHide:true,
    env:{...process.env,BOT_URL:`ws://127.0.0.1:${server.address().port}/ws/bot`,BOT_TOKEN:fakeToken,BOT_POLICY:policy,BOT_RUNTIME_NAME:policy+'-transport-test'},stdio:['ignore','pipe','pipe']});
  let loggedResolve;const logged=new Promise(resolve=>{loggedResolve=resolve;});
  let stdout='',stderr='';child.stdout.on('data',data=>{stdout+=data;if(stdout.includes('"event":"action_sent"'))loggedResolve();});
  child.stderr.on('data',data=>{stderr+=data;});
  child.on('error',rejectAction);child.on('exit',code=>{if(code)rejectAction(new Error('Client exited: '+stderr));});
  t.after(async()=>{child.kill();for(const client of server.clients)client.terminate();await new Promise(resolve=>server.close(resolve));});
  await actionReceived;
  await logged;
  const ready=stdout.split('\n').filter(Boolean).map(line=>JSON.parse(line)).find(line=>line.event==='model_ready');
  assert.equal(ready.model,model);assert.equal(ready.policySha256.length,64);
  assert.equal(ready.rangeBookSha256.length,64);
  if(policy==='v5')assert.equal(ready.evPolicySha256.length,64);
  assert.ok(!stdout.includes(fakeToken));
  const rows=fs.readFileSync(new URL(`../.runtime/${policy}-transport-test/training/decisions.jsonl`,import.meta.url),'utf8').trim().split('\n');
  const decision=JSON.parse(rows.at(-1));
  assert.deepEqual(decision.state.hero.cards,state.hero.cards);
  assert.equal(decision.state.opponent.cards,undefined);
});
