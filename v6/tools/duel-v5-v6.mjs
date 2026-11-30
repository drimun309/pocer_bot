// Offline direct duel. No room client, credentials, account actions, or network connection.
import fs from 'node:fs';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {fork} from 'node:child_process';
import {createHash} from 'node:crypto';
import {parseArgs} from 'node:util';
import {performance} from 'node:perf_hooks';
import {createV6Player} from '../v6-player.mjs';
import {createRangeEvPlayer} from '../../versions/v5-frozen-20261108/range-ev-policy.mjs';
import {Hand,RANKS,SUITS} from '../../versions/v5-frozen-20261108/.reference/room/src/poker.js';
import {seededRandom} from '../../versions/v5-frozen-20261108/.reference/room/bots/random.js';
import {legalAction} from '../../versions/v5-frozen-20261108/live-policy.mjs';

const root=fileURLToPath(new URL('../',import.meta.url)),self=fileURLToPath(import.meta.url);
const digest=value=>createHash('sha256').update(value).digest('hex');
const read=file=>JSON.parse(fs.readFileSync(file,'utf8'));

export function deckFor(seed,pair,number){
  const random=seededRandom(`${seed}/pair/${pair}/deck/${number}`);
  const deck=[...RANKS].flatMap(rank=>[...SUITS].map(suit=>rank+suit));
  for(let i=deck.length-1;i>0;i--){const j=Math.floor(random()*(i+1));[deck[i],deck[j]]=[deck[j],deck[i]];}
  return deck;
}

export function summarize(pairs,plannedMatches){
  const games=pairs.flatMap(pair=>pair.games),finished=games.filter(game=>game.v6Win!==null);
  const wins=finished.filter(game=>game.v6Win).length,completePairs=pairs.filter(pair=>pair.games.every(game=>game.v6Win!==null));
  const rates=completePairs.map(pair=>pair.games.filter(game=>game.v6Win).length/2);
  const mean=rates.length?rates.reduce((s,x)=>s+x,0)/rates.length:null;
  const se=rates.length>1?Math.sqrt(rates.reduce((s,x)=>s+(x-mean)**2,0)/(rates.length-1)/rates.length):null;
  const hands=games.reduce((s,g)=>s+g.hands,0),chips=games.reduce((s,g)=>s+g.stacks[g.v6Seat]-10000,0);
  const interval=se===null?null:[Math.max(0,mean-1.96*se),Math.min(1,mean+1.96*se)];
  return {plannedMatches,matchesPlayed:games.length,matchesFinished:finished.length,pairsCompleted:pairs.length,
    v6Wins:wins,v5Wins:finished.length-wins,censored:games.length-finished.length,totalHands:hands,
    v6WinRate:finished.length?wins/finished.length:null,pairedWinRate:mean,pairedWinRate95CI:interval,
    intervalMethod:'Normal approximation across complete duplicate pairs; a pair is the statistical cluster.',
    v6NetChips:chips,v6BbPer100InCarriedStackMatches:hands?chips/hands:null,
    complete:games.length===plannedMatches,allMatchesFinished:finished.length===plannedMatches,
    v6AdvantageDemonstrated:games.length===plannedMatches&&finished.length===plannedMatches&&interval?.[0]>.5};
}

async function worker(){
  const options=JSON.parse(process.env.POKER_DUEL_OPTIONS);let current;
  const old=[0,1].map(()=>null);
  for(let i=0;i<2;i++)old[i]=await createRangeEvPlayer({random:()=>current.random[current.actor](),samples:128,strengthSamples:16,scope:'guard'});
  const candidate=await createV6Player({checkpoint:options.checkpoint,alpha:options.alpha,evGuard:true,
    random:()=>current.random[current.actor]()});
  process.send({type:'ready',v5:old[0].identity,v6:candidate.identity});
  let busy=false;
  process.on('message',async message=>{
    if(message.type==='stop'){candidate.close();process.disconnect();return;}
    if(message.type!=='pair'||busy)return;
    busy=true;const started=performance.now(),savedRandom=Math.random;
    const games=[0,1].map(v6Seat=>({v6Seat,stacks:[10000,10000],hands:0,v6Win:null,
      modes:{},maxDecisionMs:0,decisions:0,random:null,actor:null}));
    try{
      for(let number=1;number<=options.maxHands&&games.some(g=>g.stacks.every(x=>x>0));number++){
        const deck=deckFor(options.seed,message.pair,number);
        for(const game of games){
          if(game.stacks.includes(0))continue;
          current=game;game.hands=number;
          game.random=[0,1].map(seat=>seededRandom(`${options.seed}/pair/${message.pair}/hand/${number}/seat/${seat}`));
          const hand=new Hand({number,stacks:game.stacks,button:(number-1)%2,deck});let steps=0;
          while(hand.status!=='finished'){
            if(++steps>500)throw new Error('Nonterminating hand');
            if(hand.status==='runout'){hand.advanceRunout();continue;}
            game.actor=hand.actor;Math.random=()=>game.random[game.actor]();
            const state=hand.observation(hand.actor),tick=performance.now();
            const key=`${options.seed}/pair/${message.pair}/seat/${hand.actor}`;
            const result=await(hand.actor===game.v6Seat?candidate:old[game.v6Seat]).decide(state,key);
            if(!legalAction(result.action,state.legal))throw new Error('Illegal action');
            if(hand.actor===game.v6Seat){
              game.maxDecisionMs=Math.max(game.maxDecisionMs,performance.now()-tick);
              game.modes[result.mode]=(game.modes[result.mode]??0)+1;game.decisions++;
            }
            hand.act(hand.actor,result.action);hand.assertInvariant();
          }
          game.stacks=hand.players.map(p=>p.stack);
          if(game.stacks[0]+game.stacks[1]!==20000)throw new Error('Chip conservation failure');
          if(game.stacks.includes(0))game.v6Win=game.stacks[game.v6Seat]>0;
        }
        if(number%50===0)process.send({type:'heartbeat',pair:message.pair,hand:number});
      }
      process.send({type:'result',pair:message.pair,elapsedSeconds:(performance.now()-started)/1000,
        games:games.map(({random,actor,...game})=>game)});
    }catch(error){process.send({type:'failure',pair:message.pair,error:error.stack});}
    finally{Math.random=savedRandom;busy=false;}
  });
  process.on('disconnect',()=>{candidate.close();setTimeout(()=>process.exit(),100).unref();});
}

async function main(){
  const {values}=parseArgs({options:{matches:{type:'string',default:'500'},workers:{type:'string',default:'4'},
    checkpoint:{type:'string',default:'models/deepcfr-v6/hunl-river-cfr-01/policy.pt'},
    seed:{type:'string',default:'v5-v6-independent-500-20261108-01'},'max-hands':{type:'string',default:'5000'},
    alpha:{type:'string',default:'1'},out:{type:'string',default:'models/duel-v5-v6-500-20261108'},resume:{type:'boolean',default:false}}});
  const matches=Number(values.matches),workers=Number(values.workers),maxHands=Number(values['max-hands']),alpha=Number(values.alpha);
  if(!Number.isInteger(matches)||matches<2||matches%2||!Number.isInteger(workers)||workers<1||workers>6
    ||!Number.isInteger(maxHands)||maxHands<1||!Number.isFinite(alpha)||alpha<0||alpha>1)throw new Error('Invalid duel arguments');
  const out=path.resolve(root,values.out),checkpoint=path.resolve(root,values.checkpoint);
  const frozen=path.resolve(root,'../versions/v5-frozen-20261108'),manifest=read(path.join(frozen,'FROZEN_V5.json'));
  for(const [name,expected] of Object.entries(manifest.files))if(digest(fs.readFileSync(path.join(frozen,name)))!==expected)throw new Error('Frozen V5 checksum mismatch: '+name);
  const sourceFiles=['v6-player.mjs','range-ev-policy.mjs','room_game.py','river_solver.py','tools/serve-v6.py','tools/duel-v5-v6.mjs'];
  const sourceHashes=Object.fromEntries(sourceFiles.map(name=>[name,digest(fs.readFileSync(path.join(root,name)))]));
  const identity={checkpoint,checkpointSha256:digest(fs.readFileSync(checkpoint)),seed:values.seed,matches,maxHands,alpha,sourceHashes,
    frozenManifestSha256:digest(fs.readFileSync(path.join(frozen,'FROZEN_V5.json')))};
  const primary=read(path.resolve(root,'../.runtime/status.json')),liveCandidate=read(path.join(root,'.runtime/status.json'));
  if(primary.policySha256!==manifest.live_model.policySha256||liveCandidate.checkpointSha256!==identity.checkpointSha256)
    throw new Error('Selected duel models do not match the current V5/V6 runtime identities');
  const runFile=path.join(out,'run.json'),pairFile=path.join(out,'pairs.jsonl');let run,pairs=[];
  if(fs.existsSync(runFile)){
    if(!values.resume)throw new Error('Output already exists; use --resume');
    run=read(runFile);if(JSON.stringify(run.identity)!==JSON.stringify(identity))throw new Error('Cannot resume with changed model, source, seed or rules');
    if(fs.existsSync(pairFile))pairs=fs.readFileSync(pairFile,'utf8').split('\n').filter(Boolean).map(line=>JSON.parse(line));
  }else{
    fs.mkdirSync(out,{recursive:true});
    run={schema:'v5-v6-offline-direct-duel-v1',startedAt:new Date().toISOString(),identity,
      rules:{startingStack:10000,smallBlind:50,bigBlind:100,carriedStacks:true},
      method:'Direct V5 vs V6: duplicate per-hand decks, reversed seats, same RNG by physical seat, separate V5 agents per leg.',
      liveBotsAtStart:{v5:{pid:primary.pid,tableId:primary.tableId,policySha256:primary.policySha256},
                      v6:{pid:liveCandidate.pid,tableId:liveCandidate.tableId,checkpointSha256:liveCandidate.checkpointSha256}},
      noNetwork:true,noCredentials:true};
    fs.writeFileSync(runFile,JSON.stringify(run,null,2)+'\n');
  }
  const seen=new Set(pairs.map(pair=>pair.pair));
  if(seen.size!==pairs.length||pairs.some(p=>p.pair<0||p.pair>=matches/2||p.games.length!==2))throw new Error('Invalid saved pair ledger');
  const todo=Array.from({length:matches/2},(_,i)=>i).filter(i=>!seen.has(i)),children=new Set(),active=new Map();
  const invocationStart=performance.now();let stopped=false;
  const save=()=>{
    const result={...run,summary:summarize(pairs,matches),updatedAt:new Date().toISOString(),
      currentInvocationSeconds:(performance.now()-invocationStart)/1000,activePairs:[...active.values()],
      candidates:run.candidates,liveDeploymentPerformed:false};
    const temporary=path.join(out,'results.pending.json');fs.writeFileSync(temporary,JSON.stringify(result,null,2)+'\n');
    fs.renameSync(temporary,path.join(out,'results.json'));return result;
  };
  const offlineEnv={...process.env};for(const key of Object.keys(offlineEnv))if(key.startsWith('BOT_'))delete offlineEnv[key];
  const options={checkpoint,seed:values.seed,maxHands,alpha};
  function dispatch(child){
    const pair=todo.shift();
    if(pair===undefined){active.delete(child.pid);child.send({type:'stop'});return;}
    active.set(child.pid,{pair,hand:0});child.send({type:'pair',pair});
  }
  await new Promise((resolve,reject)=>{
    let timer;
    const finish=error=>{
      if(stopped)return;stopped=true;clearInterval(timer);
      if(!error)active.clear();
      for(const child of children)if(child.connected)child.send({type:'stop'});
      save();error?reject(error):resolve();
    };
    if(!todo.length){finish();return;}
    for(let i=0;i<Math.min(workers,todo.length);i++){
      const child=fork(self,['--worker'],{windowsHide:true,env:{...offlineEnv,POKER_DUEL_OPTIONS:JSON.stringify(options)},stdio:['ignore','pipe','pipe','ipc']});
      children.add(child);child.stdout.on('data',data=>process.stdout.write(data));child.stderr.on('data',data=>process.stderr.write(data));
      child.on('message',message=>{
        try{
          if(message.type==='ready'){
            if(message.v6.checkpoint_sha256!==identity.checkpointSha256)throw new Error('Worker model identity mismatch');
            run.candidates={v5:message.v5,v6:message.v6};fs.writeFileSync(runFile,JSON.stringify(run,null,2)+'\n');dispatch(child);
          }else if(message.type==='heartbeat'){
            active.set(child.pid,{pair:message.pair,hand:message.hand});
          }else if(message.type==='result'){
            if(seen.has(message.pair)||message.pair!==active.get(child.pid)?.pair)throw new Error('Unexpected/duplicate result');
            const {type,...result}=message;pairs.push(result);seen.add(result.pair);fs.appendFileSync(pairFile,JSON.stringify(result)+'\n');
            const state=save();console.log(JSON.stringify({event:'pair_finished',pair:result.pair,...state.summary}));
            if(pairs.length===matches/2)finish();else dispatch(child);
          }else if(message.type==='failure')throw new Error(message.error);
        }catch(error){finish(error);}
      });
      child.on('error',finish);
      child.on('exit',(code)=>{children.delete(child);if(!stopped&&active.has(child.pid))finish(new Error('Duel worker exited before saving its pair: '+code));});
    }
    timer=setInterval(()=>{const state=save();console.log(JSON.stringify({event:'progress',...state.summary,activePairs:state.activePairs}));},30000);
    process.once('SIGINT',()=>finish(new Error('Interrupted; completed pairs are saved for --resume')));
    process.once('SIGTERM',()=>finish(new Error('Stopped; completed pairs are saved for --resume')));
  });
  for(const [name,expected] of Object.entries(sourceHashes))if(digest(fs.readFileSync(path.join(root,name)))!==expected)throw new Error('Source changed during duel: '+name);
  if(digest(fs.readFileSync(checkpoint))!==identity.checkpointSha256)throw new Error('Checkpoint changed during duel');
  console.log(JSON.stringify(save().summary,null,2));
}

if(path.resolve(process.argv[1]??'')===self){
  (process.argv.includes('--worker')?worker():main()).catch(error=>{console.error(error);process.exitCode=1;});
}
