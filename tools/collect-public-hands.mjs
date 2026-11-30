import fs from 'node:fs';
import path from 'node:path';
import crypto from 'node:crypto';
import { fileURLToPath } from 'node:url';
import WebSocket from 'ws';
import { observerRecords } from '../training-capture.mjs';

const root=fileURLToPath(new URL('../',import.meta.url));
const out=path.join(root,'.runtime/training');fs.mkdirSync(out,{recursive:true});
const status={pid:process.pid,connected:false,tableId:'table-baseline',hands:0,states:0,matches:0,startedAt:new Date().toISOString(),privacy:'anonymous-public-observer'};
const seenHands=new Set(),seenMatches=new Set();let lastStateHash,connection,retry,stopped=false;
// Restore deduplication keys on an observer restart.
for(const [file,set,type] of [['completed-hands.jsonl',seenHands,'hand'],['matches.jsonl',seenMatches,'match']]){
  const p=path.join(out,file);
  if(fs.existsSync(p))for(const line of fs.readFileSync(p,'utf8').split('\n').filter(Boolean)){
    const value=JSON.parse(line);set.add(type==='hand'?`${value.matchId}/${value.hand.number}`:value.matchId);
  }
}
function saveStatus(){fs.writeFileSync(path.join(out,'observer-status.json'),JSON.stringify(status,null,2));}
function save(record){
  let file;
  if(record.type==='completed-hand'){
    const key=`${record.matchId}/${record.hand.number}`;if(seenHands.has(key))return;
    seenHands.add(key);file='completed-hands.jsonl';status.hands++;
  }else if(record.type==='match-result'){
    if(seenMatches.has(record.matchId))return;seenMatches.add(record.matchId);file='matches.jsonl';status.matches++;
  }else{
    const hash=crypto.createHash('sha256').update(JSON.stringify([record.matchId,record.hand])).digest('hex');
    if(hash===lastStateHash)return;lastStateHash=hash;file='public-states.jsonl';status.states++;
  }
  fs.appendFileSync(path.join(out,file),JSON.stringify(record)+'\n');
}
function connect(){
  connection=new WebSocket('wss://room.aiartisan.ru/ws/viewer?table=table-baseline',{handshakeTimeout:10000});
  connection.on('open',()=>{status.connected=true;saveStatus();});
  connection.on('message',raw=>{
    try{
      const message=JSON.parse(raw);
      if(message.type!=='state'||message.room?.id!==status.tableId)return;
      for(const record of observerRecords(message.room))save(record);
      status.lastUpdateAt=new Date().toISOString();status.lastMatchId=message.room.matchId;saveStatus();
    }catch(error){status.lastError=error.message;saveStatus();}
  });
  connection.on('error',error=>{status.lastError=error.message;saveStatus();});
  connection.on('close',()=>{status.connected=false;saveStatus();if(!stopped)retry=setTimeout(connect,2000);});
}
for(const signal of ['SIGINT','SIGTERM'])process.on(signal,()=>{stopped=true;clearTimeout(retry);connection?.terminate();status.connected=false;saveStatus();});
connect();
