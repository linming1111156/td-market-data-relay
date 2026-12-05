#!/usr/bin/env python3
"""Build a Kaggle-only append version with verified Laya model outcomes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


DATASET_REF = "minglinl99/laya-market-paper-trade-experience"
SOURCE_KERNEL = "minglinl99/laya-gpu-loss-ablation-capture-v50"
SOURCE_DATASET_ROUND = "v105-relay-v49-15m-edge0-utcday-v1"
FEEDBACK_ROUND = "gpu-loss-ablation-capture-v50"
PROJECT_SLUG = "laya-model-feedback-gpu-recursive-round-v57"


def notebook_source(dataset_ref: str, source_kernel: str,
                   source_dataset_round: str, feedback_round: str) -> str:
    return r'''import hashlib, json, math, os, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

INPUT=Path('/kaggle/input'); WORK=Path('/kaggle/working')
DATASET_REF=__DATASET__
SOURCE_KERNEL=__KERNEL__
EXPECTED_DATASET_ROUND=__DATASET_ROUND__
FEEDBACK_ROUND=__FEEDBACK_ROUND__
OUT=WORK/'laya-paper-trade-experience-model-feedback-v50'
IS_RECURSIVE='recursive-round' in FEEDBACK_ROUND
SUMMARY_NAME=('laya-recursive-gpu-round-summary.json' if IS_RECURSIVE
              else 'laya-market-gpu-loss-ablation-v50-summary.json')
SUMMARY_SCHEMA=('td_market_data_laya_recursive_gpu_round' if IS_RECURSIVE
                else 'td_market_data_laya_gpu_loss_ablation')

def canonical(value):
 return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))

def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
 return h.hexdigest()

def jsonl_rows(path):
 rows=[]
 with path.open(encoding='utf-8') as stream:
  for line_number,line in enumerate(stream,1):
   if not line.strip(): continue
   try: rows.append(json.loads(line))
   except ValueError as error: raise ValueError(f'invalid JSONL at {path}:{line_number}') from error
 return rows

def dataset_root(expected_round):
 matches=[]
 for manifest_path in INPUT.rglob('manifest.json'):
  try: candidate=json.loads(manifest_path.read_text(encoding='utf-8'))
  except (OSError,ValueError): continue
  if (candidate.get('schema')=='td_market_data_laya_paper_trade_round'
      and candidate.get('version')==1
      and candidate.get('round_id')==expected_round):
   matches.append(manifest_path.parent)
 if len(matches)!=1:
  raise FileNotFoundError(f'expected one cumulative experience input for {expected_round}; found {len(matches)}')
 return matches[0]

experience=dataset_root(EXPECTED_DATASET_ROUND)
experience_manifest_path=experience/'manifest.json'
experience_manifest_sha256=sha256(experience_manifest_path)
manifest=json.loads(experience_manifest_path.read_text(encoding='utf-8'))
if manifest.get('schema')!='td_market_data_laya_paper_trade_round' or manifest.get('version')!=1:
 raise ValueError('unsupported cumulative experience manifest')
if manifest.get('round_id')!=EXPECTED_DATASET_ROUND:
 raise ValueError(f'expected cumulative head {EXPECTED_DATASET_ROUND}; found {manifest.get("round_id")}')
for name in ('paper-trade-decisions.jsonl','quality-events.jsonl'):
 path=experience/name
 expected=(manifest.get('files') or {}).get(name) or {}
 if not path.is_file() or sha256(path)!=expected.get('sha256'):
  raise ValueError('cumulative experience source hash mismatch: '+name)

summaries=[]
for path in sorted(set(WORK.rglob(SUMMARY_NAME)) | set(INPUT.rglob(SUMMARY_NAME))):
 try: value=json.loads(path.read_text(encoding='utf-8'))
 except (OSError,ValueError): continue
 summaries.append((path,value))
if len(summaries)!=1: raise FileNotFoundError(f'expected one source kernel summary; found {len(summaries)}')
summary_path,summary=summaries[0]
if summary.get('schema')!=SUMMARY_SCHEMA or summary.get('version')!=1:
 raise ValueError('source GPU kernel did not publish the expected summary schema')
if IS_RECURSIVE and summary.get('status')!='trained_and_frozen_evaluated':
 raise ValueError('source recursive GPU kernel has not completed training and frozen evaluation')
gpu_device=str(summary.get('gpu_device') or '')
if 'Tesla' not in gpu_device:
 raise ValueError(f'source summary does not prove a Tesla GPU: {gpu_device!r}')
branches=summary.get('branches')
if not isinstance(branches,list) or not branches:
 raise ValueError('source summary has no fine-tuning branches')

def find_hashed_file(name,digest):
 matches=[]
 for path in sorted(set(WORK.rglob(name)) | set(INPUT.rglob(name))):
  if not path.is_file(): continue
  try:
   if sha256(path)==digest: matches.append(path)
  except OSError: continue
 if not matches:
  raise FileNotFoundError(f'no mounted {name} matches SHA {digest}')
 return matches[0]

decisions_path=experience/'paper-trade-decisions.jsonl'
decisions=jsonl_rows(decisions_path)
by_timestamp={}
for index,row in enumerate(decisions):
 timestamp=row.get('decision_time_unix_ms')
 if not isinstance(timestamp,int) or isinstance(timestamp,bool):
  raise ValueError(f'cumulative row {index} lacks an integer decision timestamp')
 by_timestamp.setdefault(timestamp,[]).append(index)
sample_ids=[row.get('sample_id') for row in decisions]
if any(not isinstance(value,str) for value in sample_ids) or len(sample_ids)!=len(set(sample_ids)):
 raise ValueError('cumulative dataset sample IDs are invalid or duplicated')

new_decisions={}
annotated_timestamps=set()
branch_summaries=[]
strategy_names=[]
for branch in branches:
 loss=branch.get('loss')
 if branch.get('status','complete')!='complete' or loss not in ('rlcd','soft-ce'):
  raise ValueError('source kernel contains an incomplete or unknown loss branch')
 run_sha=branch.get('run_json_sha256')
 if not isinstance(run_sha,str) or len(run_sha)!=64:
  raise ValueError('branch is missing its run.json SHA-256')
 run_path=find_hashed_file('run.json',run_sha)
 run=json.loads(run_path.read_text(encoding='utf-8'))
 if run.get('schema')!='td_market_data_laya_market_finetune':
  raise ValueError('branch run manifest schema mismatch')
 config=run.get('train_config') or {}
 recurrent_depth=config.get('recurrent_depth',1)
 if not isinstance(recurrent_depth,int) or recurrent_depth not in (1,2,3):
  raise ValueError('branch has an unsupported recurrent depth')
 freeze_encoder=config.get('freeze_encoder')
 if not isinstance(freeze_encoder,bool):
  raise ValueError('branch run manifest is missing encoder freeze state')
 encoder_state='frozen' if freeze_encoder else 'unfrozen'
 strategy=('laya_'+FEEDBACK_ROUND.replace('-','_')+'_'+loss.replace('-','_')
           +f'_depth_{recurrent_depth}_encoder_{encoder_state}')
 if strategy in (manifest.get('strategies') or []):
  raise ValueError('feedback strategy already exists in cumulative dataset: '+strategy)
 if config.get('device')!='cuda' or float(run.get('actual_gpu_hours') or 0)<=0:
  raise ValueError('branch manifest does not prove CUDA training time')
 if config.get('loss')!=loss:
  raise ValueError('branch loss does not match its run manifest')
 prediction_sha=branch.get('prediction_sha') or run.get('trading_evaluation_predictions_sha256')
 evaluation_sha=branch.get('evaluation_sha') or run.get('evaluation_jsonl_sha256')
 if not isinstance(prediction_sha,str) or not isinstance(evaluation_sha,str):
  raise ValueError('branch is missing prediction/evaluation provenance hashes')
 prediction_path=find_hashed_file('trading-evaluation-predictions.json',prediction_sha)
 evaluation_path=find_hashed_file('evaluation.jsonl',evaluation_sha)
 predictions=json.loads(prediction_path.read_text(encoding='utf-8'))
 evaluation=jsonl_rows(evaluation_path)
 if not isinstance(predictions,list) or len(predictions)!=len(evaluation) or not evaluation:
  raise ValueError('prediction and frozen evaluation row counts differ')
 timestamps=[]
 for row,prediction in zip(evaluation,predictions,strict=True):
  timestamp=row.get('decision_time_unix_ms')
  truth=(row.get('expected') or {}).get('target_position')
  outcome=row.get('outcome') or {}
  forward=outcome.get('forward_mark_return_bps')
  cost=outcome.get('round_trip_cost_bps')
  if (not isinstance(timestamp,int) or isinstance(timestamp,bool)
      or truth not in ('flat','long','short')
      or prediction.get('decision_time_unix_ms')!=timestamp
      or prediction.get('actual')!=truth
      or prediction.get('predicted') not in ('flat','long','short')
      or not isinstance(forward,(int,float)) or not math.isfinite(float(forward))
      or not isinstance(cost,(int,float)) or not math.isfinite(float(cost))
      or prediction.get('forward_mark_return_bps')!=forward
      or prediction.get('round_trip_cost_bps')!=cost):
   raise ValueError('prediction does not match its matured frozen evaluation outcome')
  timestamps.append(timestamp)
  position=1 if prediction['predicted']=='long' else -1 if prediction['predicted']=='short' else 0
  gross=position*float(forward)
  charged_cost=float(cost) if position else 0.0
  net=gross-charged_cost
  outcome_class='flat' if net==0 else 'profitable' if net>0 else 'loss-making'
  probabilities=prediction.get('probabilities') or {}
  result={'action':prediction['predicted'],'evaluation_role':prediction.get('evaluation_role','unspecified'),
   'confidence':max(probabilities.values()) if probabilities else None,
   'probabilities':probabilities,'estimated_net_return_bps':round(net,6),
   'outcome_class':outcome_class,'gross_return_bps':round(gross,6),
   'round_trip_cost_bps':round(charged_cost,6),
   'outcome_status':'matured','is_profitable':None if outcome_class=='flat' else outcome_class=='profitable',
   'is_valid_sample':True,'validity_reasons':[],
   'execution_status':'simulated_fill' if position else 'no_trade',
   'source_model_kernel':SOURCE_KERNEL,'source_run_json_sha256':run_sha,
   'prediction_file_sha256':prediction_sha}
  previous_indexes=by_timestamp.get(timestamp,[])
  original=canonical(row)
  matching_indexes=[index for index in previous_indexes
                    if canonical(decisions[index].get('source_record'))==original]
  if not matching_indexes:
   original=canonical(row)
   sample_id=hashlib.sha256(f'{FEEDBACK_ROUND}:{evaluation_sha}:{timestamp}:{hashlib.sha256(original.encode()).hexdigest()}'.encode()).hexdigest()
   new_row=new_decisions.get(timestamp)
   if new_row is None:
    source_state=row.get('state') or {}
    new_row={'round_id':FEEDBACK_ROUND,'record_type':'paper_trade_decision','sample_id':sample_id,
     'decision_time_unix_ms':timestamp,'source_split':'evaluation',
     'source_train_sha256':run.get('train_jsonl_sha256'),
     'source_evaluation_sha256':evaluation_sha,
     'features':source_state.get('market_features'),
     'market_context':source_state.get('market_context'),
     'available_targets':source_state.get('available_targets'),
     'source_label':truth,'forward_mark_return_bps':float(forward),
     'round_trip_cost_bps':float(cost),'label_matures_at_unix_ms':timestamp+15*60_000,
     'record_validity':'valid','validity_reasons':[],
     'simulation_status':'scored','simulation_reason':None,'fold_utc_day':None,
     'outcome_status':'matured','strategies':{},'strategy_training_metadata':{},
     'source_record':row,'source_record_sha256':hashlib.sha256(original.encode()).hexdigest(),
     'model_rounds':[FEEDBACK_ROUND]}
    new_decisions[timestamp]=new_row
   elif canonical(new_row['source_record'])!=original:
    raise ValueError('two loss branches disagree on a shared evaluation row')
   new_row['strategies'][strategy]=result
  else:
   existing=decisions[matching_indexes[0]]
   if existing.get('record_validity') not in ('valid','invalid'):
    raise ValueError('existing decision has an unsupported validity state')
   existing.setdefault('strategies',{})[strategy]={**result,
    'is_valid_sample':existing.get('record_validity')=='valid',
    'validity_reasons':list(existing.get('validity_reasons') or [])}
   existing.setdefault('model_rounds',[])
   if FEEDBACK_ROUND not in existing['model_rounds']: existing['model_rounds'].append(FEEDBACK_ROUND)
   annotated_timestamps.add(timestamp)
  if strategy not in strategy_names: strategy_names.append(strategy)
  if any(b<=a for a,b in zip(timestamps,timestamps[1:])):
   raise ValueError('frozen evaluation timestamps are not strictly increasing')
 metrics=run.get('trading_evaluation') or {}
 branch_summaries.append({'loss':loss,'strategy':strategy,'run_json_sha256':run_sha,
  'recurrent_depth':recurrent_depth,'encoder_unfrozen':not freeze_encoder,
  'prediction_sha256':prediction_sha,'evaluation_sha256':evaluation_sha,
  'evaluation_rows':len(evaluation),'actual_gpu_hours':run.get('actual_gpu_hours'),
  'training_metrics':run.get('training_result'),'trading_evaluation':metrics})

if len(strategy_names)!=len(branches): raise ValueError('not all model branches were recorded')
for timestamp,row in new_decisions.items():
 if len(row['strategies'])!=len(branches): raise ValueError('paired branches do not cover identical timestamps')
decisions.extend(new_decisions[key] for key in sorted(new_decisions))
decisions.sort(key=lambda row:row['decision_time_unix_ms'])
if len({row['sample_id'] for row in decisions})!=len(decisions):
 raise ValueError('appended model rows create duplicate sample IDs')

# Kaggle interactive sessions retain /kaggle/working across cell retries. Remove
# only this generated packaging directory so a retry after a partial publish
# does not stop at FileExistsError; source inputs and training artifacts remain.
if OUT.exists(): shutil.rmtree(OUT)
OUT.mkdir(parents=True,exist_ok=True)
shutil.copy2(experience/'quality-events.jsonl',OUT/'quality-events.jsonl')
with (OUT/'paper-trade-decisions.jsonl').open('wb') as stream:
 for row in decisions: stream.write((canonical(row)+'\n').encode('utf-8'))
# Rebuild the canonical view on every append publication. Keep model evaluation
# roles as explicit ledgers so retrospective rows can never be counted as fresh.
training_groups={}; training_rejected=Counter(); evaluation_ledger={}
fresh_forward_ledger={}; retrospective_ledger={}
for row in decisions:
 ts=row.get('decision_time_unix_ms'); source=row.get('source_record')
 if (row.get('record_type')!='paper_trade_decision' or row.get('record_validity')!='valid'
     or row.get('outcome_status')!='matured' or not isinstance(ts,int)
     or isinstance(ts,bool) or not isinstance(source,dict)):
  training_rejected['not_valid_matured_source_row']+=1; continue
 label=(source.get('expected') or {}).get('target_position')
 outcome=source.get('outcome') or {}; forward=outcome.get('forward_mark_return_bps'); cost=outcome.get('round_trip_cost_bps')
 features=row.get('features'); context=row.get('market_context'); source_state=source.get('state') or {}
 if (label not in ('flat','long','short') or row.get('source_label')!=label
     or not isinstance(forward,(int,float)) or not math.isfinite(float(forward))
     or not isinstance(cost,(int,float)) or not math.isfinite(float(cost))
     or row.get('forward_mark_return_bps')!=forward or row.get('round_trip_cost_bps')!=cost
     or not isinstance(features,dict) or not features or source_state.get('market_features')!=features
     or not isinstance(source.get('questions'),dict) or not isinstance(context,dict)
     or context.get('schema')!='td_market_data_laya_point_in_time_context_v1'
     or context.get('context_time_unix_ms')!=ts):
  training_rejected['invalid_or_unverified_training_fields']+=1; continue
 source=dict(source); source_state=dict(source_state)
 source_state['market_context']=context; source_state['market_features']=features; source['state']=source_state
 training_projection={'timestamp':ts,'features':features,'context':context,
  'questions':source.get('questions'),'expected':source.get('expected'),
  'outcome':source.get('outcome'),'available_targets':source_state.get('available_targets')}
 training_groups.setdefault(ts,[]).append((source,training_projection))
 for strategy,result in (row.get('strategies') or {}).items():
  if not isinstance(result,dict): continue
  role=result.get('evaluation_role')
  if role not in ('fresh_future','historical_retrospective'): continue
  ledger_row={'decision_time_unix_ms':ts,'sample_id':row.get('sample_id'),
   'source_label':label,'forward_mark_return_bps':float(forward),
   'round_trip_cost_bps':float(cost),'strategy':strategy,'evaluation_role':role,
   'action':result.get('action'),'estimated_net_return_bps':result.get('estimated_net_return_bps'),
   'outcome_class':result.get('outcome_class'),'model_rounds':row.get('model_rounds',[])}
  evaluation_ledger[(ts,strategy)]=ledger_row
  (fresh_forward_ledger if role=='fresh_future' else retrospective_ledger)[(ts,strategy)]=ledger_row
canonical_training={}; conflicting_training=set(); duplicate_training_rows=0
for ts,items in training_groups.items():
 unique={canonical(projection):source for source,projection in items}
 if len(unique)>1:
  conflicting_training.add(ts); training_rejected['conflicting_timestamp_groups']+=1; continue
 canonical_training[ts]=next(iter(unique.values())); duplicate_training_rows+=len(items)-1
training_view_path=OUT/'laya-training-history-v1.jsonl'
with training_view_path.open('wb') as stream:
 for ts in sorted(canonical_training): stream.write((canonical(canonical_training[ts])+'\n').encode('utf-8'))
def write_ledger(name,items):
 path=OUT/name
 with path.open('wb') as stream:
  for key in sorted(items): stream.write((canonical(items[key])+'\n').encode('utf-8'))
 return path
evaluation_ledger_path=write_ledger('laya-evaluation-history-v1.jsonl',evaluation_ledger)
fresh_ledger_path=write_ledger('laya-fresh-forward-evaluations-v1.jsonl',fresh_forward_ledger)
retrospective_ledger_path=write_ledger('laya-historical-retrospective-evaluations-v1.jsonl',retrospective_ledger)
training_labels=Counter((row.get('expected') or {}).get('target_position') for row in canonical_training.values())
ordered_history=[canonical_training[ts] for ts in sorted(canonical_training)]
history_cut=max(1,int(len(ordered_history)*0.8))
holdout_source=ordered_history[history_cut:]
if not holdout_source and ordered_history: holdout_source=ordered_history[-1:]
holdout_start=holdout_source[0]['decision_time_unix_ms'] if holdout_source else None
next_round_training=[row for row in ordered_history[:history_cut]
 if holdout_start is not None and row['decision_time_unix_ms']//60_000+15<=holdout_start//60_000]
if holdout_source and not next_round_training: next_round_training=ordered_history[:history_cut]
previously_fresh_times={row['decision_time_unix_ms'] for row in fresh_forward_ledger.values()}
next_round_holdout=[]
for source in holdout_source:
 row=dict(source); ts=row['decision_time_unix_ms']
 row['evaluation_role']='historical_reserved_for_next_round'
 row['previously_fresh_forward']=ts in previously_fresh_times
 next_round_holdout.append(row)
next_round_training_path=OUT/'laya-next-round-training-v1.jsonl'
with next_round_training_path.open('wb') as stream:
 for row in next_round_training: stream.write((canonical(row)+'\n').encode('utf-8'))
next_round_holdout_path=OUT/'laya-next-round-holdout-v1.jsonl'
with next_round_holdout_path.open('wb') as stream:
 for row in next_round_holdout: stream.write((canonical(row)+'\n').encode('utf-8'))
layout_manifest_path=OUT/'laya-experience-layout-manifest.json'
layout_manifest={'schema':'td_market_data_laya_experience_layout','version':1,
 'source_dataset_ref':DATASET_REF,'source_manifest_sha256':experience_manifest_sha256,
 'training_history_file':training_view_path.name,'training_history_rows':len(canonical_training),
 'training_label_counts':dict(sorted(training_labels.items())),
 'next_round_training_file':next_round_training_path.name,
 'next_round_training_rows':len(next_round_training),
 'next_round_holdout_file':next_round_holdout_path.name,
 'next_round_holdout_rows':len(next_round_holdout),
 'next_round_holdout_label_counts':dict(sorted(Counter(row['expected']['target_position'] for row in next_round_holdout).items())),
 'next_round_holdout_start_unix_ms':holdout_start,
 'next_round_holdout_end_unix_ms':next_round_holdout[-1]['decision_time_unix_ms'] if next_round_holdout else None,
 'next_round_holdout_previously_fresh_decisions':sum(1 for row in next_round_holdout if row['previously_fresh_forward']),
 'next_round_holdout_role':'historical_reserved; do not describe as new future data',
 'identical_duplicate_rows_collapsed':duplicate_training_rows,
 'conflicting_timestamp_groups_excluded':len(conflicting_training),
 'rejected_rows':dict(sorted(training_rejected.items())),
 'evaluation_ledger_file':evaluation_ledger_path.name,
 'evaluation_strategy_rows':len(evaluation_ledger),
 'fresh_forward_file':fresh_ledger_path.name,
 'fresh_forward_strategy_rows':len(fresh_forward_ledger),
 'historical_retrospective_file':retrospective_ledger_path.name,
 'historical_retrospective_strategy_rows':len(retrospective_ledger),
 'semantics':{'training_history':'Canonical matured real outcomes; labels are never model predictions.',
  'fresh_forward':'Only explicitly tagged fresh_future outcomes count as fresh.',
  'historical_retrospective':'Historical evaluations remain retrospective and are never counted as fresh.'}}
layout_manifest_path.write_text(json.dumps(layout_manifest,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
quality_rows=jsonl_rows(experience/'quality-events.jsonl')
validity=Counter(row.get('record_validity','unknown') for row in decisions)
market_contexts=[row.get('market_context') for row in decisions]
context_rows=[item for item in market_contexts if isinstance(item,dict)]
funding_rows=sum(isinstance(((item.get('funding_estimate') or {}).get('rate')),(int,float))
                 for item in context_rows)
funding_time_rows=sum(isinstance(((item.get('funding_estimate') or {}).get('next_funding_time_unix_ms')),int)
                      for item in context_rows)
trade_flow_rows=sum(isinstance(item.get('trade_flow'),dict) for item in context_rows)
manifest['model_evaluation_rounds']=manifest.get('model_evaluation_rounds',[])+[{
 'round_id':FEEDBACK_ROUND,'source_kernel':SOURCE_KERNEL,
 'source_summary_sha256':sha256(summary_path),
 'source_experience_manifest_sha256':experience_manifest_sha256,
 'gpu_device':gpu_device,'evaluation_rows_per_branch':branch_summaries[0]['evaluation_rows'],
 'new_decision_rows':len(new_decisions),
 'existing_decision_rows_annotated':len(annotated_timestamps),
 'branches':branch_summaries}]
manifest['strategies']=sorted(set(manifest.get('strategies',[]))|set(strategy_names))
manifest['source_kernels']=sorted(set(manifest.get('source_kernels',[]))|{SOURCE_KERNEL})
counts=manifest.setdefault('counts',{})
counts['source_decision_rows']=len(decisions)
counts['valid_decision_records']=validity.get('valid',0)
counts['invalid_decision_records']=validity.get('invalid',0)
counts['historical_rows_not_scored']=sum(row.get('simulation_status')!='scored' for row in decisions)
counts['market_context_present_rows']=len(context_rows)
counts['market_context_missing_rows']=len(decisions)-len(context_rows)
counts['funding_rate_available_rows']=funding_rows
counts['funding_time_available_rows']=funding_time_rows
counts['trade_flow_available_rows']=trade_flow_rows
counts['quality_event_records']=len(quality_rows)
layout_files={}
for path in (training_view_path,evaluation_ledger_path,fresh_ledger_path,retrospective_ledger_path,
             next_round_training_path,next_round_holdout_path,layout_manifest_path):
 layout_files[path.name]={'rows':sum(1 for line in path.open(encoding='utf-8') if line.strip()),'sha256':sha256(path)}
 manifest['training_view']={'schema':'td_market_data_laya_canonical_training_view','version':1,
  'file':training_view_path.name,'rows':len(canonical_training),
  'verified_context_reconciled_rows':sum(1 for ts in training_groups if ts in canonical_training),
  'duplicate_rows_collapsed':duplicate_training_rows,
  'conflicting_timestamp_groups_excluded':len(conflicting_training),
  'rejected_rows':dict(sorted(training_rejected.items())),
  'label_counts':dict(sorted(training_labels.items()))}
manifest['evaluation_layout']={'schema':'td_market_data_laya_evaluation_ledgers','version':1,
 'evaluation_strategy_rows':len(evaluation_ledger),
 'fresh_forward_strategy_rows':len(fresh_forward_ledger),
 'historical_retrospective_strategy_rows':len(retrospective_ledger),
 'next_round_training_rows':len(next_round_training),
 'next_round_holdout_rows':len(next_round_holdout),
 'next_round_holdout_previously_fresh_decisions':sum(1 for row in next_round_holdout if row['previously_fresh_forward']),
 'semantics':'Only fresh_future role rows count as fresh; historical_retrospective remains historical evidence.'}
for name,item in layout_files.items(): manifest['files'][name]=item
manifest['files']['paper-trade-decisions.jsonl']={'rows':len(decisions),
 'sha256':sha256(OUT/'paper-trade-decisions.jsonl')}
manifest['files']['quality-events.jsonl']={'rows':len(quality_rows),
 'sha256':sha256(OUT/'quality-events.jsonl')}
metadata_path=OUT/'dataset-metadata.json'
metadata={'id':DATASET_REF,'title':'Laya Market Paper Trade Experience',
 'licenses':[{'name':'CC0-1.0'}]}
metadata_path.write_text(canonical(metadata)+'\n',encoding='utf-8')
manifest_path=OUT/'manifest.json'
manifest_path.write_text(canonical(manifest)+'\n',encoding='utf-8')

token=None
try:
 from kaggle_secrets import UserSecretsClient
 token=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
except Exception:
 token=os.environ.get('KAGGLE_API_TOKEN')
env=os.environ.copy()
if token: env['KAGGLE_API_TOKEN']=token
cli=shutil.which('kaggle')
if cli is None:
 subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','kaggle'],check=True)
 cli=shutil.which('kaggle')
if cli is None: raise RuntimeError('Kaggle CLI unavailable')
listing=subprocess.run([cli,'datasets','list','--mine'],capture_output=True,text=True,env=env)
if listing.returncode!=0: raise RuntimeError('Kaggle authentication/list failed; configure KAGGLE_API_TOKEN Secret')
if DATASET_REF not in listing.stdout: raise RuntimeError('cumulative private dataset is not visible to Kaggle CLI')
publish=subprocess.run([cli,'datasets','version','-p',str(OUT),'-m',
 'Add verified GPU model evaluation '+FEEDBACK_ROUND,'-r','zip'],capture_output=True,text=True,env=env)
if publish.returncode!=0:
 raise RuntimeError('Kaggle dataset version publication failed: '+publish.stderr[-2000:])
result={'schema':'td_market_data_laya_model_feedback_publication_v1',
 'status':'published_version','dataset_ref':DATASET_REF,'source_kernel':SOURCE_KERNEL,
 'source_experience_manifest_sha256':experience_manifest_sha256,
 'published_experience_manifest_sha256':sha256(manifest_path),
 'published_experience_round_id':manifest.get('round_id'),
 'model_evaluation_round_id':FEEDBACK_ROUND,
 'new_decision_rows':len(new_decisions),'cumulative_decision_rows':len(decisions),
 'next_round_training_rows':len(next_round_training),
 'next_round_holdout_rows':len(next_round_holdout),
 'next_round_holdout_previously_fresh_decisions':sum(1 for row in next_round_holdout if row['previously_fresh_forward']),
 'cumulative_valid_decisions':validity.get('valid',0),
 'cumulative_invalid_decisions':validity.get('invalid',0),
 'branches':branch_summaries,'gpu_device':gpu_device}
print(json.dumps(result,ensure_ascii=False,sort_keys=True,default=str),flush=True)
'''.replace('__DATASET__', repr(dataset_ref)).replace(
        '__KERNEL__', repr(source_kernel)).replace(
        '__DATASET_ROUND__', repr(source_dataset_round)).replace(
        '__FEEDBACK_ROUND__', repr(feedback_round))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--dataset-ref", default=DATASET_REF)
    parser.add_argument("--source-kernel", default=SOURCE_KERNEL)
    parser.add_argument("--source-dataset-round", default=SOURCE_DATASET_ROUND)
    parser.add_argument("--feedback-round", default=FEEDBACK_ROUND)
    parser.add_argument("--artifact-dataset-ref", default="",
                        help="Optional private dataset containing the frozen GPU run artifacts")
    args = parser.parse_args()
    # Keep every recursive feedback publication on the existing Kaggle project.
    # The model round belongs in notebook code and dataset notes, not the project slug.
    slug = PROJECT_SLUG
    source = notebook_source(args.dataset_ref, args.source_kernel,
                             args.source_dataset_round, args.feedback_round)
    notebook = {
        "cells": [
            {"cell_type": "markdown", "id": "model-feedback-notes", "metadata": {},
             "source": "Append verified predictions and matured outcomes from a completed GPU fine-tuning kernel to a new private cumulative dataset version. This notebook does data packaging only; it does not train a model. Raw data and outputs stay in Kaggle.\n"},
            {"cell_type": "code", "id": "append-model-feedback", "execution_count": None,
             "metadata": {}, "outputs": [], "source": source},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    target = args.output_dir / slug
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{slug}.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, separators=(",", ":")) + "\n")
    metadata = {
        "id": f"minglinl99/{slug}", "title": "Laya Model Feedback gpu-recursive-round-v57",
        "code_file": f"{slug}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": True, "keywords": ["laya", "model-feedback"],
        "dataset_sources": [args.dataset_ref] + ([args.artifact_dataset_ref]
            if args.artifact_dataset_ref else []),
        "kernel_sources": [args.source_kernel],
        "competition_sources": [], "model_sources": [],
    }
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"prepared {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
