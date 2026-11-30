// Explicit user-requested lab trial, separate from statistical promotion of a champion.
import fs from 'node:fs';
import path from 'node:path';
import {createHash} from 'node:crypto';

const digest=value=>createHash('sha256').update(value).digest('hex');
function readLiveStatus(file){
  // The unchanged V5 client rewrites this JSON while playing; retry a partial snapshot.
  const delay=new Int32Array(new SharedArrayBuffer(4));
  for(let attempt=0;attempt<10;attempt++){
    try{return JSON.parse(fs.readFileSync(file,'utf8'));}
    catch(error){
      if(!(error instanceof SyntaxError)||attempt===9)throw error;
      Atomics.wait(delay,0,0,20);
    }
  }
}
export function validateTrial(root,trial,token){
  if(trial.schema!=='v6-user-requested-trial-v1'||trial.user_authorized!==true
    ||!['table-monte-carlo','table-open'].includes(trial.table_id)||![0,1].includes(trial.seat)||!/^[-a-f0-9]{36}$/.test(trial.bot_id??''))
    throw new Error('Invalid explicit V6 trial scope');
  const primary=readLiveStatus(path.resolve(root,'../.runtime/status.json'));
  if(trial.bot_id===primary.botId)
    throw new Error('V6 trial must use a separate bot from the playing V5');
  if(trial.v5_duel===true){
    if(trial.table_id!=='table-monte-carlo'||trial.opponent_bot_id!==primary.botId
      ||primary.tableId!==trial.table_id||primary.seat!==1-trial.seat)
      throw new Error('V6 duel requires the specified V5 in the opposite seat at table 02');
  }else if(trial.table_id===primary.tableId){
    throw new Error('V6 trial must use a separate table unless a V5 duel is explicitly authorized');
  }
  if(digest(token)!==trial.token_sha256)throw new Error('V6 trial token does not match its separate profile');
  const checkpoint=path.resolve(root,trial.checkpoint);
  if(path.relative(root,checkpoint).startsWith('..')||digest(fs.readFileSync(checkpoint))!==trial.checkpoint_sha256)
    throw new Error('V6 trial checkpoint checksum mismatch');
  const report=JSON.parse(fs.readFileSync(path.resolve(root,trial.report),'utf8'));
  if(report.checkpoint_sha256!==trial.checkpoint_sha256||report.checkpoint!==trial.checkpoint||!report.checks?.all_passed)
    throw new Error('V6 trial must reference the checked candidate');
  return checkpoint;
}

export function assertTrialAssignment(trial,assignment){
  if(trial&&(assignment.botId!==trial.bot_id||assignment.tableId!==trial.table_id||assignment.seat!==trial.seat))
    throw new Error('V6 trial received a bot/table/seat outside the user-requested scope');
}
