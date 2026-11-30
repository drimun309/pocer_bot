// Evaluation-only player. Credentials and the running V5 client's socket are never accessed.
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {createRangeEvPlayer} from '../versions/v5-frozen-20261108/range-ev-policy.mjs';
import {createRangeEvPlayer as guardV6Policy} from './range-ev-policy.mjs';

export async function createV6Player({checkpoint,random=Math.random,alpha=1,evGuard=true}={}){
  if(!checkpoint||!Number.isFinite(alpha)||alpha<0||alpha>1)throw new Error('Specify a checkpoint and alpha in [0,1]');
  const fallback=await createRangeEvPlayer({random:()=>random(),samples:128,strengthSamples:16,scope:'guard'});
  const child=spawn(fileURLToPath(new URL('./.venv/Scripts/python.exe',import.meta.url)),
    [fileURLToPath(new URL('./tools/serve-v6.py',import.meta.url)),checkpoint],{cwd:new URL('./',import.meta.url),windowsHide:true,stdio:['pipe','pipe','pipe']});
  let readyResolve,readyReject,serial=0,stderr='';
  const ready=new Promise((resolve,reject)=>{readyResolve=resolve;readyReject=reject;}),pending=new Map();
  child.stderr.on('data',data=>{stderr+=data;});
  createInterface({input:child.stdout}).on('line',line=>{
    const message=JSON.parse(line);if(message.ready)return readyResolve(message);
    const item=pending.get(message.id);if(!item)return;
    pending.delete(message.id);clearTimeout(item.timer);message.error?item.reject(new Error(message.error)):item.resolve(message);
  });
  const fail=error=>{readyReject(error);for(const item of pending.values()){clearTimeout(item.timer);item.reject(error);}pending.clear();};
  child.on('error',fail);child.on('exit',code=>fail(new Error(`V6 inference exited (${code}): ${stderr}`)));
  const identity=await ready,depths=identity.depths;
  async function neuralDecision(state){
    const id=++serial,response=new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{pending.delete(id);reject(new Error('V6 inference timeout'));},5000);
      pending.set(id,{resolve,reject,timer});
    });
    child.stdin.write(JSON.stringify({id,state})+'\n');
    const {options}=await response;let draw=random(),selected=options.at(-1);
    for(const option of options){draw-=option.probability;if(draw<0){selected=option;break;}}
    return {action:selected.action,mode:'deep-cfr-v6',options,blueprintOptions:options.map(o=>({token:String(o.slot),prob:o.probability,
      action:o.action.kind==='raise_to'?'raise':o.action.kind,toAmount:o.action.amount}))};
  }
  const guarded=evGuard?await guardV6Policy({random:()=>random(),samples:128,strengthSamples:16,scope:'guard',
    basePlayer:{identity,decide:neuralDecision}}):null;
  return {identity:{...identity,retains_v5_ev_guard:evGuard},setRandom(value){random=value;},close(){child.kill();},async decide(state,matchKey='offline'){
    const depth=Math.min(state.hero.stack+state.hero.total,state.opponent.stack+state.opponent.total)/state.bigBlind;
    if(identity.policy_streets&&!identity.policy_streets.includes(state.street)||depth<Math.min(...depths)||depth>Math.max(...depths)||state.history.length>identity.history_limit||alpha===0||alpha<1&&random()>alpha){
      const result=await fallback.decide(state,matchKey);return {...result,mode:'v5-reserve'};
    }
    const result=guarded?await guarded.decide(state,matchKey):await neuralDecision(state);
    return {...result,mode:result.evGuard?.changed?'deep-cfr-v6+ev':'deep-cfr-v6'};
  }};
}
