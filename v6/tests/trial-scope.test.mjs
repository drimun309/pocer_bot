import test from 'node:test';
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import {createHash} from 'node:crypto';
import {validateTrial,assertTrialAssignment} from '../trial-scope.mjs';

test('user-requested trial binds the checked model, separate token, bot, table and seat',()=>{
  const directory=fs.mkdtempSync(path.join(os.tmpdir(),'poker-v6-scope-'));
  const root=path.join(directory,'v6');fs.mkdirSync(root);fs.mkdirSync(path.join(directory,'.runtime'));
  fs.writeFileSync(path.join(directory,'.runtime/status.json'),JSON.stringify({botId:'11111111-1111-1111-1111-111111111111',tableId:'table-baseline'}));
  fs.writeFileSync(path.join(root,'policy.pt'),'test-model');
  const hash=value=>createHash('sha256').update(value).digest('hex');
  const trial={schema:'v6-user-requested-trial-v1',user_authorized:true,table_id:'table-monte-carlo',seat:0,
    bot_id:'22222222-2222-2222-2222-222222222222',token_sha256:hash('bot_separate_v6'),
    checkpoint:'policy.pt',checkpoint_sha256:hash('test-model'),report:'report.json'};
  fs.writeFileSync(path.join(root,'report.json'),JSON.stringify({checkpoint:'policy.pt',checkpoint_sha256:trial.checkpoint_sha256,checks:{all_passed:true}}));
  assert.equal(validateTrial(root,trial,'bot_separate_v6'),path.join(root,'policy.pt'));
  const originalRead=fs.readFileSync,primaryPath=path.join(directory,'.runtime/status.json');let partialReads=0;
  fs.readFileSync=function(file,...options){
    if(file===primaryPath&&partialReads++===0)return '';
    return originalRead.call(this,file,...options);
  };
  try{assert.equal(validateTrial(root,trial,'bot_separate_v6'),path.join(root,'policy.pt'));assert.ok(partialReads>=2);}
  finally{fs.readFileSync=originalRead;}
  const thirdTable={...trial,table_id:'table-open',seat:1};
  assert.equal(validateTrial(root,thirdTable,'bot_separate_v6'),path.join(root,'policy.pt'));
  assert.doesNotThrow(()=>assertTrialAssignment(thirdTable,{botId:trial.bot_id,tableId:'table-open',seat:1}));
  assert.throws(()=>assertTrialAssignment(thirdTable,{botId:trial.bot_id,tableId:'table-open',seat:0}),/outside/);
  assert.throws(()=>validateTrial(root,{...trial,table_id:'table-baseline'},'bot_separate_v6'),/Invalid/);
  assert.throws(()=>validateTrial(root,trial,'bot_wrong_token'),/token does not match/);
  assert.throws(()=>validateTrial(root,{...trial,bot_id:'11111111-1111-1111-1111-111111111111'},'bot_separate_v6'),/separate bot/);
  fs.writeFileSync(primaryPath,JSON.stringify({botId:'11111111-1111-1111-1111-111111111111',tableId:'table-monte-carlo',seat:0}));
  const duel={...trial,seat:1,v5_duel:true,opponent_bot_id:'11111111-1111-1111-1111-111111111111'};
  assert.equal(validateTrial(root,duel,'bot_separate_v6'),path.join(root,'policy.pt'));
  assert.throws(()=>validateTrial(root,{...duel,v5_duel:false},'bot_separate_v6'),/separate table/);
  assert.throws(()=>validateTrial(root,{...duel,opponent_bot_id:'wrong'},'bot_separate_v6'),/opposite seat/);
  assert.throws(()=>validateTrial(root,{...duel,seat:0},'bot_separate_v6'),/opposite seat/);
  assert.throws(()=>validateTrial(root,{...duel,table_id:'table-open'},'bot_separate_v6'),/opposite seat/);
  assert.throws(()=>validateTrial(root,{...duel,bot_id:duel.opponent_bot_id},'bot_separate_v6'),/separate bot/);
  fs.writeFileSync(primaryPath,JSON.stringify({botId:duel.opponent_bot_id,tableId:'table-baseline',seat:0}));
  const correct={botId:trial.bot_id,tableId:trial.table_id,seat:trial.seat};
  assert.doesNotThrow(()=>assertTrialAssignment(trial,correct));
  for(const wrong of [{botId:'wrong'},{tableId:'table-baseline'},{seat:1}])
    assert.throws(()=>assertTrialAssignment(trial,{...correct,...wrong}),/outside/);
  fs.writeFileSync(path.join(root,'policy.pt'),'changed');
  assert.throws(()=>validateTrial(root,trial,'bot_separate_v6'),/checksum mismatch/);
});
