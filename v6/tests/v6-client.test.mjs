import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {spawn} from 'node:child_process';
import {WebSocketServer} from 'ws';
import {Hand} from '../.reference/room/src/poker.js';
import {legalAction} from '../live-policy.mjs';

const root=fileURLToPath(new URL('../',import.meta.url));
const testRelease=path.join(root,'.runtime/v6-test-release.json');
fs.mkdirSync(path.dirname(testRelease),{recursive:true});
fs.writeFileSync(testRelease,JSON.stringify({private_lab_trial_ready:false,
  checkpoint:process.env.V6_TEST_CHECKPOINT??'models/deepcfr-v6/hunl-balanced-all/policy.pt'}));

test('unreleased V6 cannot connect without an explicit loopback-only test override', {timeout:15000},async t=>{
  const server=new WebSocketServer({host:'127.0.0.1',port:0});await new Promise(resolve=>server.once('listening',resolve));
  let connections=0;server.on('connection',()=>connections++);
  t.after(()=>new Promise(resolve=>server.close(resolve)));
  const child=spawn(process.execPath,['live-bot.mjs'],{cwd:root,windowsHide:true,env:{...process.env,
    BOT_TOKEN:'bot_v6_local_test',BOT_POLICY:'v6',BOT_URL:`ws://127.0.0.1:${server.address().port}/ws/bot`,
    BOT_V6_TEST_RELEASE:testRelease,BOT_V6_ALLOW_UNRELEASED:'0',BOT_RUNTIME_NAME:'v6-block-test'},stdio:['ignore','ignore','pipe']});
  let stderr='';child.stderr.on('data',data=>{stderr+=data;});
  const code=await new Promise((resolve,reject)=>{child.on('error',reject);child.on('exit',resolve);});
  assert.notEqual(code,0);assert.match(stderr,/has not passed the strength gate/);assert.equal(connections,0);
});

test('isolated V6 client authenticates and sends a legal action to a local test room', {timeout:30000},async t=>{
  const server=new WebSocketServer({host:'127.0.0.1',port:0});await new Promise(resolve=>server.once('listening',resolve));
  let resolveAction,rejectAction;const actionReceived=new Promise((resolve,reject)=>{resolveAction=resolve;rejectAction=reject;});
  const hand=new Hand({stack:2000});
  while(hand.street!=='river')hand.act(hand.actor,{kind:hand.legal().check?'check':'call'});
  const state=hand.observation(hand.actor);
  server.on('connection',(socket,request)=>{
    assert.equal(request.headers.authorization,'Bearer bot_v6_local_test');
    socket.on('message',raw=>{try{
      const message=JSON.parse(raw);
      if(message.type==='hello'){
        socket.send(JSON.stringify({type:'session.accepted',botId:'offline-v6',tableId:'offline-room',seat:0}));
        socket.send(JSON.stringify({type:'action.request',tableId:'offline-room',matchId:'offline-v6-match',
          requestId:'v6-request',expiresAt:Date.now()+10000,state}));
      }else if(message.type==='action.submit'){
        assert.ok(legalAction(message.action,state.legal));socket.send(JSON.stringify({type:'action.received',requestId:message.requestId}));resolveAction(message);
      }
    }catch(error){rejectAction(error);}});
  });
  const child=spawn(process.execPath,['live-bot.mjs'],{cwd:root,windowsHide:true,env:{...process.env,
    BOT_TOKEN:'bot_v6_local_test',BOT_POLICY:'v6',BOT_URL:`ws://127.0.0.1:${server.address().port}/ws/bot`,
    BOT_V6_TEST_RELEASE:testRelease,BOT_V6_ALLOW_UNRELEASED:'1',BOT_RUNTIME_NAME:'v6-client-test'},stdio:['ignore','pipe','pipe']});
  let stdout='',stderr='';child.stdout.on('data',data=>{stdout+=data;});child.stderr.on('data',data=>{stderr+=data;});
  child.on('error',rejectAction);child.on('exit',code=>{if(code)rejectAction(new Error(stderr));});
  t.after(async()=>{child.kill();for(const socket of server.clients)socket.terminate();await new Promise(resolve=>server.close(resolve));});
  await actionReceived;
  const ready=stdout.split('\n').filter(Boolean).map(line=>JSON.parse(line)).find(r=>r.event==='model_ready');
  assert.equal(ready.model,'deep-cfr-v6');assert.equal(ready.policySha256.length,64);assert.ok(!stdout.includes('bot_v6_local_test'));
});
