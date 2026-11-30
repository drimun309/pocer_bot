// Compare full state transitions against the pinned arena, including partial all-ins and refunds.
import fs from 'node:fs';
import crypto from 'node:crypto';
import {spawn} from 'node:child_process';
import {createInterface} from 'node:readline';
import {Hand,RANKS,SUITS} from '../.reference/room/src/poker.js';
import {seededRandom} from '../.reference/room/bots/random.js';

const random=seededRandom('v6-arena-parity-20261108');
const canonical=value=>Array.isArray(value)?value.map(canonical):value&&typeof value==='object'?
  Object.fromEntries(Object.keys(value).sort().map(k=>[k,canonical(value[k])])):value;
const digest=value=>crypto.createHash('sha256').update(JSON.stringify(canonical(value))).digest('hex');
const view=hand=>({status:hand.status,street:hand.street,actor:hand.actor,board:hand.board,pot:hand.pot,
  players:hand.players,legal:[hand.legal(0),hand.legal(1)],history:hand.events,
  result:hand.result?Object.fromEntries(Object.entries(hand.result).filter(([k])=>k!=='evaluations')):null});
const python=new URL('../.venv/Scripts/python.exe',import.meta.url),script=new URL('../room_game.py',import.meta.url);
const child=spawn(python.pathname.replace(/^\//,''),[script.pathname.replace(/^\//,'')],{cwd:new URL('../',import.meta.url),windowsHide:true,stdio:['pipe','pipe','pipe']});
const pending=[];let stderr='';child.stderr.on('data',data=>{stderr+=data;});
createInterface({input:child.stdout}).on('line',line=>pending.shift()?.resolve(JSON.parse(line)));
child.on('error',error=>{for(const item of pending)item.reject(error);});
child.on('exit',code=>{if(code)for(const item of pending)item.reject(new Error(stderr));});
let transitions=0,showdowns=0,refunds=0;
try{
  for(let trial=0;trial<2000;trial++){
    const deck=[...RANKS].flatMap(r=>[...SUITS].map(s=>r+s));
    for(let i=51;i>0;i--){const j=Math.floor(random()*(i+1));[deck[i],deck[j]]=[deck[j],deck[i]];}
    const depths=[25,50,75,100,150,200,500,1000,2000,4000,6000,10000];
    const stacks=[depths[Math.floor(random()*depths.length)],depths[Math.floor(random()*depths.length)]],button=trial%2;
    const hand=new Hand({deck,stacks,button}),actions=[],hashes=[digest(view(hand))];
    while(hand.status!=='finished'){
      if(actions.length>500)throw new Error('Nonterminating arena hand');
      let action,seat=hand.actor;
      if(hand.status==='runout'){action={kind:'runout'};hand.advanceRunout();}
      else{
        const legal=hand.legal(),options=[{kind:legal.check?'check':'call'}];
        if(legal.fold)options.push({kind:'fold'});
        if(legal.raiseTo)for(const amount of [legal.raiseTo.min,legal.raiseTo.max,Math.floor((legal.raiseTo.min+legal.raiseTo.max)/2)])options.push({kind:'raise_to',amount});
        action=options[Math.floor(random()*options.length)];hand.act(seat,action);
      }
      actions.push({seat,action});hashes.push(digest(view(hand)));transitions++;hand.assertInvariant();
    }
    if(hand.result.reason==='showdown')showdowns++;
    refunds+=hand.events.filter(e=>e.kind==='refund').length;
    const response=new Promise((resolve,reject)=>pending.push({resolve,reject}));
    child.stdin.write(JSON.stringify({deck,stacks,button,actions})+'\n');
    const result=await response;
    if(result.error||JSON.stringify(result.hashes)!==JSON.stringify(hashes)){
      fs.writeFileSync(new URL('../models/v6-parity-failure.json',import.meta.url),JSON.stringify({trial,deck,stacks,button,actions,expected:hashes,actual:result},null,2));
      throw new Error(`Arena/Python mismatch at hand ${trial}: ${result.error??'state hash'}`);
    }
  }
  const report={schema:'v6-room-engine-parity',hands:2000,transitions,showdowns,refunds,buttons:[0,1],all_states_identical:true};
  fs.writeFileSync(new URL('../models/v6-engine-parity.json',import.meta.url),JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify(report));
}finally{child.kill();}
