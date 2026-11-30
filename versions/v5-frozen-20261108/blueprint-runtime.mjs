// Execute the pinned MIT reference implementation; keep the arena's card evaluator.
import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { gunzipSync } from 'node:zlib';
import { stripTypeScriptTypes } from 'node:module';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { legalAction, fallback } from './live-policy.mjs';
import { loadHeadsUpRanges, preflopRangeMix } from './heads-up-ranges.mjs';

const root=fileURLToPath(new URL('./',import.meta.url));
const source=path.join(root,'.reference/gto-blueprint');
const evaluator=pathToFileURL(path.join(root,'.reference/room/bots/evaluator.js')).href;
const urls=new Map();
function compile(name,imports='') {
  let code=fs.readFileSync(path.join(source,'src/core/blueprint',name+'.ts'),'utf8');
  code=code.replace(/^import[\s\S]*?from\s*['"][^'"]+['"];?\r?$/gm,'');
  // Native strip mode cannot erase constructor parameter properties.
  code=code.replace('constructor(private readonly d: BucketTableData) {','constructor(d: BucketTableData) { this.d = d;');
  const javascript=stripTypeScriptTypes(imports+'\n'+code);
  const url='data:text/javascript;base64,'+Buffer.from(javascript).toString('base64');
  urls.set(name,url);return url;
}

let loaded;
let studentLoaded,shortLoaded;
export async function loadFullBlueprint() {
  if(loaded)return loaded;
  const manifest=JSON.parse(fs.readFileSync(path.join(root,'configs/full-blueprint.json'),'utf8'));
  for(const [name,hash] of Object.entries(manifest.assets)) {
    const bytes=fs.readFileSync(path.join(source,'blueprint/web',name));
    if(crypto.createHash('sha256').update(bytes).digest('hex')!==hash)throw new Error('Blueprint asset checksum mismatch: '+name);
  }
  const loaderUrl=compile('loader',`import { scoreSeven as evaluateHand } from ${JSON.stringify(evaluator)};`);
  const tablesUrl=compile('web-tables',`import { scoreSeven as evaluateHand } from ${JSON.stringify(evaluator)};
    import { riverBucketFromEhs } from ${JSON.stringify(loaderUrl)};`);
  const treeUrl=compile('abstract-tree'),translationUrl=compile('translate');
  const agentUrl=compile('agent',`import { rootState, legalActions, applyAction, potFraction, walkTokens } from ${JSON.stringify(treeUrl)};
    import { translateSize } from ${JSON.stringify(translationUrl)};`);
  const [loader,tables,tree,agents]=await Promise.all([import(loaderUrl),import(tablesUrl),import(treeUrl),import(agentUrl)]);
  const read=name=>gunzipSync(fs.readFileSync(path.join(source,'blueprint/web',name)));
  const blueprint=loader.Blueprint.parse(read('policy.gpobp.gz'));
  const meta=JSON.parse(fs.readFileSync(path.join(source,'blueprint/web/meta.json'),'utf8'));
  const bytes=read('boards.u32.gz'),keys=Array.from({length:bytes.length/4},(_,i)=>bytes.readUInt32LE(i*4));
  const nf=meta.files.flop.boards;
  const buckets=new tables.BucketTables({flop:read('flop.u8.gz'),turn:read('turn.u8.gz'),
    flopKeys:keys.slice(0,nf),turnKeys:keys.slice(nf),riverBounds:blueprint.header.abstraction.river_bounds,buckets:blueprint.header.buckets});
  const rules=tree.parseTreeDescription(blueprint.header.tree_config);
  loaded={blueprint,buckets,rules,tree,BlueprintAgent:agents.BlueprintAgent,manifest,loader};
  return loaded;
}

// Trainer IDs: rank * 4 + suit, with h/d/c/s as documented by its bucket exporter.
const sourceCard=card=>'23456789TJQKA'.indexOf(card.rank??card[0])*4+'hdcs'.indexOf(card.suit??card[1]);
export function toBlueprintState(state,matchKey='offline') {
  const players=[null,null];
  for(const p of [state.hero,state.opponent])players[p.seat]={name:'seat'+p.seat,stack:p.stack,currentBet:p.contribution};
  const actionHistory={preflop:[],flop:[],turn:[],river:[]};
  for(const e of state.history)if(['fold','check','call','raise'].includes(e.kind))actionHistory[e.street].push({type:e.kind,amount:e.amount,playerName:'seat'+e.seat});
  const blind=state.history.find(e=>e.kind==='blind'&&e.seat===state.button);
  return {players,heroIndex:state.hero.seat,dealerIndex:state.button,smallBlind:blind?.amount??state.bigBlind/2,bigBlind:state.bigBlind,
    currentBet:Math.max(state.hero.contribution,state.opponent.contribution),minRaise:state.legal.raiseTo?.min??state.hero.stack+state.hero.contribution,
    street:state.street,heroCards:state.hero.cards.map(c=>({rank:c[0],suit:c[1]})),communityCards:state.board.map(c=>({rank:c[0],suit:c[1]})),
    actionHistory,handNumber:state.hand,tableId:matchKey};
}

export async function createBlueprintPlayer({random=Math.random,student=null,policy='teacher',shortstack=false,preflopRanges=false}={}) {
  const full=await loadFullBlueprint();let lastLookup;
  const rangePack=preflopRanges?loadHeadsUpRanges():null;
  if(rangePack&&rangePack.book.source.policy_sha256!==full.manifest.policy_sha256)throw new Error('HU range teacher mismatch');
  let active=full.blueprint,gates;
  if(policy==='student') {
    if(!studentLoaded){
      const meta=JSON.parse(fs.readFileSync(path.join(root,'models/blueprint-v4-export.json'),'utf8'));
      const policyBytes=fs.readFileSync(path.join(root,'models/blueprint-v4-policy.gpobp.gz'));
      const gateBytes=fs.readFileSync(path.join(root,'models/blueprint-v4-gates.gz'));
      const hash=bytes=>crypto.createHash('sha256').update(bytes).digest('hex');
      if(hash(policyBytes)!==meta.policy_sha256||hash(gateBytes)!==meta.gates_sha256||meta.teacher_source_sha256!==full.manifest.policy_sha256)
        throw new Error('Distilled policy provenance mismatch');
      studentLoaded={blueprint:full.loader.Blueprint.parse(gunzipSync(policyBytes)),gates:gunzipSync(gateBytes),meta};
    }
    active=studentLoaded.blueprint;gates=studentLoaded.gates;
  }
  if(shortstack&&!shortLoaded){
    const bytes=fs.readFileSync(path.join(root,'models/shortstack-v4.json'));
    if(studentLoaded?.meta.shortstack_sha256&&crypto.createHash('sha256').update(bytes).digest('hex')!==studentLoaded.meta.shortstack_sha256)
      throw new Error('Shortstack policy checksum mismatch');
    shortLoaded=JSON.parse(bytes);
    if(shortLoaded.schema!=='hu-shortstack-cfr-v4'||shortLoaded.classes.length!==169||!shortLoaded.profiles.length)
      throw new Error('Invalid shortstack policy');
    for(const profile of shortLoaded.profiles)for(const name of ['sb_shove','bb_call'])
      if(profile[name].length!==169||profile[name].some(p=>!Number.isFinite(p)||p<0||p>1))throw new Error('Invalid shortstack probabilities');
  }
  const stats={answered:0,fallbacks:0,shortStackAnswered:0,neuralAnswered:0,teacherSafeguard:0};
  const policySource={async policy(history,hole,board){
    const node=active.findNode(history);
    if(node<0)throw new Error('Unknown abstract betting history');
    const bucket=full.buckets.bucket(hole.map(sourceCard),board.map(sourceCard));
    const answer=active.strategyAt(node,bucket);
    if(!answer.visited)throw new Error('Unvisited blueprint infoset');
    const actions=active.children(node).map(c=>c.token),original=full.blueprint.node(node);
    lastLookup={node,bucket,street:active.node(node).street,neural:!!gates?.[original.strategyOffset+bucket*original.nact]};
    let probs=student?await student({...lastLookup,actions,teacher:answer.probs}):answer.probs;
    if(rangePack&&lastLookup.street===0){
      const chart=preflopRangeMix(rangePack.book.classes[bucket],history);
      if(chart.options.some((a,i)=>a.token!==actions[i])||chart.options.length!==actions.length)throw new Error('HU range actions differ from blueprint');
      probs=chart.options.map(a=>a.probability);
      lastLookup={...lastLookup,neural:false,range_source:'hu-preflop-mccfr-100bb',rangeReferenceDepthBb:100};
    }
    return {toks:actions,probs,bucket};
  }};
  const makeAgent=()=>new full.BlueprintAgent({rules:full.rules,source:policySource,rng:random,deterministicTranslation:true});
  let agent=makeAgent();
  return {stats,identity:{...(policy==='student'?studentLoaded.meta:{model:'full-blueprint-teacher'}),
    ...(rangePack?{range_book_sha256:rangePack.manifest.range_book_sha256}:{})},async decide(state,matchKey='offline'){
    const depth=Math.min(state.hero.stack+state.hero.total,state.opponent.stack+state.opponent.total)/state.bigBlind;
    const events=state.history.filter(e=>e.street==='preflop'&&['call','check','raise','fold'].includes(e.kind));
    const unopened=state.hero.seat===state.button&&events.length===0;
    const facingShove=state.hero.seat!==state.button&&events.length===1&&events[0].kind==='raise'
      &&(state.opponent.stack===0||state.legal.call===state.hero.stack);
    if(shortstack&&state.street==='preflop'&&depth<=25&&(unopened||facingShove)&&state.legal.call>0){
      const bucket=full.buckets.bucket(state.hero.cards.map(sourceCard),[]),profiles=shortLoaded.profiles;
      let upper=profiles.findIndex(p=>p.depth_bb>=depth);if(upper<0)upper=profiles.length-1;
      const lower=Math.max(0,upper-1),lo=profiles[lower],hi=profiles[upper];
      const mix=lo===hi?0:Math.max(0,Math.min(1,(Math.log(depth)-Math.log(lo.depth_bb))/(Math.log(hi.depth_bb)-Math.log(lo.depth_bb))));
      const key=unopened?'sb_shove':'bb_call';const probability=depth<1?1:(1-mix)*lo[key][bucket]+mix*hi[key][bucket];
      const take=random()<probability;
      const action=take?(unopened&&state.legal.raiseTo?{kind:'raise_to',amount:state.legal.raiseTo.max}:{kind:'call'}):{kind:'fold'};
      if(!legalAction(action,state.legal))throw new Error('Illegal shortstack action');
      stats.shortStackAnswered++;return {action,mode:'shortstack-cfr-v4',depthBb:depth,probability};
    }
    const input=toBlueprintState(state,matchKey);
    try {
      const decision=await agent.decide(input);
      if(decision.fallback)throw new Error(decision.fallback);
      const action=decision.action==='raise'||decision.action==='allin'?{kind:'raise_to',amount:decision.toAmount}:{kind:decision.action};
      if(!legalAction(action,state.legal))throw new Error('Translated action is not legal');
      stats.answered++;
      if(lastLookup.neural)stats.neuralAnswered++;else stats.teacherSafeguard++;
      return {action,mode:lastLookup.range_source?'hu-preflop-ranges-v1':lastLookup.neural?'blueprint-student-v4':'full-blueprint-teacher',
        ...lastLookup,depthBb:depth,blueprintOptions:decision.options,
        ...(lastLookup.range_source?{rangeDepthExact:depth===100}:{})};
    }catch(error){
      this.stats.fallbacks++;agent=makeAgent();return fallback(state,error.message);
    }
  }};
}
