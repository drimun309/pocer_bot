import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';
import { createInterface } from 'node:readline';
import WebSocket from 'ws';
import { preflop, fallback, handFeatures, legalAction } from './live-policy.mjs';
import { createBlueprintPlayer } from './blueprint-runtime.mjs';
import { privateTrainingObservation } from './training-capture.mjs';
import { controlSettings, startControlPanel } from '../control-panel/server.mjs';
import { createTurnController } from '../control-panel/turns.mjs';
import { validateTrial, assertTrialAssignment } from './trial-scope.mjs';

const root=path.dirname(fileURLToPath(import.meta.url));
const runtimeName=process.env.BOT_RUNTIME_NAME;
if(runtimeName&&!/^[a-z0-9-]+$/i.test(runtimeName))throw new Error('Invalid runtime name');
const runtime=path.join(root,'.runtime',runtimeName??'');fs.mkdirSync(runtime,{recursive:true});
const token=process.env.BOT_TOKEN;
const url=process.env.BOT_URL || 'wss://room.aiartisan.ru/ws/bot';
if(!token || !/^bot_[A-Za-z0-9_-]+$/.test(token)) throw new Error('Set BOT_TOKEN in the ignored .env file');
const destination=new URL(url);
if(destination.origin!=='wss://room.aiartisan.ru' && !['localhost','127.0.0.1'].includes(destination.hostname)) throw new Error('Unapproved bot token destination');
const selectedPolicy=process.env.BOT_POLICY??'v3';
if(!['v3','v4','v5','v6'].includes(selectedPolicy))throw new Error('BOT_POLICY must be v3, v4, v5 or v6');
const loopback=['localhost','127.0.0.1'].includes(destination.hostname);
let release,checkpoint,trial;
if(selectedPolicy==='v6'){
  if(process.env.BOT_V6_TRIAL){
    trial=JSON.parse(fs.readFileSync(path.resolve(root,process.env.BOT_V6_TRIAL),'utf8'));
    checkpoint=validateTrial(root,trial,token);
  }else{
  const releaseFile=loopback&&process.env.BOT_V6_TEST_RELEASE?process.env.BOT_V6_TEST_RELEASE:path.join(root,'models/v6-release.json');
  release=JSON.parse(fs.readFileSync(releaseFile,'utf8'));
  if(!release.private_lab_trial_ready&&!(loopback&&process.env.BOT_V6_ALLOW_UNRELEASED==='1'))
    throw new Error('V6 has not passed the strength gate; the playing V5 remains unchanged');
  checkpoint=path.resolve(root,release.checkpoint);
  }
}
const control = controlSettings(process.env);
let panel;
const useV4=selectedPolicy!=='v3';
const status={pid:process.pid,connected:false,model:selectedPolicy==='v6'?'deep-cfr-v6':selectedPolicy==='v5'?'range-ev-v5':useV4?'full-game-v4':'postflop-v3',modes:{},startedAt:new Date().toISOString()};
if(trial)status.trial={botId:trial.bot_id,tableId:trial.table_id,seat:trial.seat,userAuthorized:true};
function record(event,details={}) {
  const item={at:new Date().toISOString(),event,...details};
  fs.appendFileSync(path.join(runtime,'events.jsonl'),JSON.stringify(item)+'\n');
  fs.writeFileSync(path.join(runtime,'status.json'),JSON.stringify(status,null,2));
  console.log(JSON.stringify(item));
}
const worker=useV4?null:spawn(path.join(root,'.venv/Scripts/python.exe'),['-u',path.join(root,'live_policy.py')],{cwd:root,windowsHide:true,stdio:['pipe','pipe','pipe']});
worker?.stderr.on('data',data=>fs.appendFileSync(path.join(runtime,'worker-errors.log'),data));
let readyResolve,readyReject;
const ready=new Promise((resolve,reject)=>{readyResolve=resolve;readyReject=reject;});
let serial=0,socket,retry,stopped=false;
const waiting=new Map(),responses=new Map();
const v4Player=!useV4?null:selectedPolicy==='v6'?
  await(await import('./v6-player.mjs')).createV6Player({checkpoint}):selectedPolicy==='v5'?
  await(await import('./range-ev-policy.mjs')).createRangeEvPlayer({samples:128,strengthSamples:16,scope:'guard'}):
  await createBlueprintPlayer({policy:'student',shortstack:true,preflopRanges:true});
if(v4Player){status.policySha256=v4Player.identity.policy_sha256??v4Player.identity.checkpoint_sha256;status.checkpointSha256=v4Player.identity.checkpoint_sha256;
  status.rangeBookSha256=v4Player.identity.range_book_sha256;
  status.evPolicySha256=v4Player.identity.range_ev_source_sha256;readyResolve();}
if(worker)createInterface({input:worker.stdout}).on('line',line=>{
  let message;try{message=JSON.parse(line);}catch{return record('worker_protocol_error');}
  if(message.ready)return readyResolve();
  const pending=waiting.get(message.id);if(!pending)return;
  waiting.delete(message.id);clearTimeout(pending.timer);
  message.error?pending.reject(new Error(message.error)):pending.resolve(message);
});
worker?.on('error',error=>readyReject(error));
worker?.on('exit',code=>{readyReject(new Error('Inference worker exited'));record('worker_exit',{code});shutdown(1);});
function infer(state,deadline) {
  return new Promise((resolve,reject)=>{
    const id=++serial;
    const features=handFeatures(state.board);
    const remaining=Math.min(6500,deadline-Date.now()-500);
    if(remaining<100)return reject(new Error('Insufficient inference budget'));
    const timer=setTimeout(()=>{waiting.delete(id);reject(new Error('Inference timeout'));},remaining);
    waiting.set(id,{resolve,reject,timer});
    worker.stdin.write(JSON.stringify({id,state,features})+'\n');
  });
}
async function onRequest(message,connection) {
  if(trial){
    try{assertTrialAssignment(trial,{botId:status.botId,tableId:message.tableId,seat:message.state.hero.seat});}
    catch(error){record('trial_scope_rejected',{reason:error.message});shutdown(1);return;}
  }
  if(responses.has(message.requestId)) {
    if(connection.readyState===WebSocket.OPEN && Date.now()<message.expiresAt)connection.send(JSON.stringify(responses.get(message.requestId)));
    return;
  }
  turns.request(message, connection);
}
async function decideAutomatically(message) {
  try {
    const result=v4Player?await v4Player.decide(message.state,message.matchId??message.tableId):
      message.state.street==='preflop'?preflop(message.state):await infer(message.state,message.expiresAt);
    if(!legalAction(result.action,message.state.legal))throw new Error('Inference action outside legal bounds');
    return result;
  }catch(error){return fallback(message.state,error.message);}
}
function sendAction(message, connection, result, started) {
  const reply={type:'action.submit',requestId:message.requestId,action:result.action};
  connection.send(JSON.stringify(reply));
  responses.set(message.requestId,reply);if(responses.size>256)responses.delete(responses.keys().next().value);
  if(result.mode!=='manual' && process.env.BOT_RECORD_TRAINING!=='0'){
    const training=path.join(runtime,'training');fs.mkdirSync(training,{recursive:true});
    fs.appendFileSync(path.join(training,'decisions.jsonl'),JSON.stringify({at:new Date().toISOString(),
      model:status.model,policySha256:status.policySha256,rangeBookSha256:status.rangeBookSha256,evPolicySha256:status.evPolicySha256,
      matchId:message.matchId,tableId:message.tableId,requestId:message.requestId,
      state:privateTrainingObservation(message.state),action:result.action,mode:result.mode,
      options:result.blueprintOptions,evGuard:result.evGuard})+'\n');
  }
  status.modes[result.mode]=(status.modes[result.mode]||0)+1;
  status.lastAction={at:new Date().toISOString(),hand:message.state.hand,street:message.state.street,action:result.action,mode:result.mode};
  record('action_sent',{model:status.model,matchId:message.matchId,requestId:message.requestId,
    tableId:message.tableId,hand:message.state.hand,street:message.state.street,action:result.action,
    mode:result.mode,elapsedMs:Date.now()-started,rangeSource:result.range_source,projectedActions:result.projected_actions,
    extrapolatedContext:result.extrapolated_context,depthBb:result.depthBb,abstractNode:result.node,privateBucket:result.bucket,
    rangeReferenceDepthBb:result.rangeReferenceDepthBb,rangeDepthExact:result.rangeDepthExact,reason:result.reason,evGuard:result.evGuard});
}
const turns = createTurnController({
  initialMode: control.mode,
  canAct: connection => connection === socket && connection.readyState === WebSocket.OPEN,
  legalAction,
  decide: decideAutomatically,
  send: sendAction,
  changed: () => panel?.publish(),
  reportError: error => record('request_error', { reason: error.message }),
});
function connect() {
  const connection=new WebSocket(url,{headers:{Authorization:`Bearer ${token}`},handshakeTimeout:10000});socket=connection;
  connection.on('open',()=>connection.send(JSON.stringify({type:'hello',protocol:'lab-v1'})));
  connection.on('message',raw=>{
    let message;try{message=JSON.parse(raw);}catch{return record('invalid_server_json');}
    if(message.type==='session.accepted'||message.type==='seat.assigned') {
      try{assertTrialAssignment(trial,{botId:message.botId??status.botId,tableId:message.tableId,seat:message.seat});}
      catch(error){record('trial_scope_rejected',{reason:error.message});shutdown(1);return;}
      Object.assign(status,{connected:true,botId:message.botId??status.botId,tableId:message.tableId,seat:message.seat});
      panel?.publish();
      record(message.type,{botId:status.botId,tableId:status.tableId,seat:status.seat});
    }
    if(message.type==='seat.released'){
      status.tableId=null;status.seat=null;turns.clear();record('seat.released');if(trial)shutdown();
    }
    if(message.type==='action.request')onRequest(message,connection).catch(error=>record('request_error',{reason:error.message}));
    if(message.type==='action.received'||message.type==='action.rejected')turns.acknowledge(message,connection);
    if(message.type==='action.received')record('action_received',{requestId:message.requestId});
    if(message.type==='action.rejected')record('action_rejected',{reason:message.reason});
  });
  connection.on('error',error=>record('connection_error',{reason:error.message}));
  connection.on('close',code=>{
    if(connection!==socket)return;
    status.connected=false;turns.clear();
    record('connection_closed',{code});if(!stopped)retry=setTimeout(connect,2000);
  });
}
function shutdown(code=0) {
  if(stopped)return;stopped=true;clearTimeout(retry);status.connected=false;record('stopped');
  turns.clear();panel?.close();
  socket?.terminate();worker?.kill();v4Player?.close?.();process.exitCode=code;setTimeout(()=>process.exit(code),100).unref();
}
for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>shutdown());
await ready;
if (control.port) {
  panel = await startControlPanel({
    port: control.port,
    turns,
    getStatus: () => ({ connected: status.connected, tableId: status.tableId, seat: status.seat, model: status.model }),
    onError: error => record('control_panel_error', { reason: error.message }),
  });
  record('control_panel_ready', { url: panel.origin });
}
record('model_ready',{model:status.model,policySha256:status.policySha256,checkpointSha256:status.checkpointSha256,
  rangeBookSha256:status.rangeBookSha256,evPolicySha256:status.evPolicySha256});connect();
