#!/usr/bin/env python3
"""Build the Kaggle CPU Relay archive preparation and cache notebook."""
from __future__ import annotations

import base64
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATASETS = [
    "minglinl99/td-market-vps-captures",
    "minglinl99/td-market-vps-captures-increment-20261120",
    "minglinl99/laya-market-paper-trade-experience",
]


def embedded_sources() -> dict[str, str]:
    paths = [ROOT / "bulk_engine/Cargo.toml", ROOT / "bulk_engine/Cargo.lock"]
    paths.extend(sorted((ROOT / "bulk_engine/src").glob("*.rs")))
    paths.append(ROOT / "offline_rl/scripts/laya_market_finetune.py")
    return {
        path.relative_to(ROOT).as_posix(): base64.b64encode(path.read_bytes()).decode("ascii")
        for path in paths
    }


def make_notebook() -> dict:
    files = json.dumps(embedded_sources(), separators=(",", ":"))
    setup = r'''import base64, hashlib, json, math, os, shutil, subprocess, sys
from collections import Counter
from pathlib import Path

FILES=json.loads(__FILES__)
ROOT=Path('/kaggle/working/laya-cpu-data-preparation-source')
for name,payload in FILES.items():
 path=ROOT/name; path.parent.mkdir(parents=True,exist_ok=True)
 path.write_bytes(base64.b64decode(payload))
if shutil.which('cargo') is None:
 subprocess.run(['bash','-lc',"curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal"],check=True)
os.environ['PATH']=str(Path.home()/'.cargo'/'bin')+os.pathsep+os.environ.get('PATH','')
os.environ['CARGO_TARGET_DIR']='/tmp/laya-cpu-data-preparation-cargo'
INPUT=Path('/kaggle/input'); WORK=Path('/kaggle/working')
BASE_REF='minglinl99/td-market-vps-captures'
INCREMENT_REF='minglinl99/td-market-vps-captures-increment-20261120'
EXPERIENCE_REF='minglinl99/laya-market-paper-trade-experience'

def dataset_root(ref):
 slug=ref.split('/')[-1]
 found={p.resolve() for p in INPUT.rglob(slug) if p.is_dir() and p.name==slug}
 if len(found)!=1: raise FileNotFoundError(f'mounted dataset {ref}: found {len(found)}')
 return next(iter(found))

def sha256(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
 return h.hexdigest()

def canonical(value):
 return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))

def read_jsonl(path):
 rows=[]
 with path.open(encoding='utf-8') as stream:
  for line_no,line in enumerate(stream,1):
   if not line.strip(): continue
   try: rows.append(json.loads(line))
   except ValueError as error: raise ValueError(f'invalid JSONL {path}:{line_no}') from error
 return rows

base=dataset_root(BASE_REF); increment=dataset_root(INCREMENT_REF)
experience=dataset_root(EXPERIENCE_REF)
relay_manifest=increment/'relay-increment-manifest.json'
relay_manifest_data=json.loads(relay_manifest.read_text(encoding='utf-8'))
loss_ledger=increment/'.relay-losses.jsonl'
relay_loss_ledger_sha256=sha256(loss_ledger) if loss_ledger.is_file() else None
if loss_ledger.is_file():
 relay_loss_source=loss_ledger.name
 relay_losses=[]
 for line_no,line in enumerate(loss_ledger.read_text(encoding='utf-8').splitlines(),1):
  if not line.strip(): continue
  try: relay_losses.append(json.loads(line))
  except ValueError as error: raise ValueError(f'invalid Relay loss ledger row {line_no}') from error
 relay_manifest_data['remote_loss_records']=relay_losses
else:
 relay_loss_source='relay-increment-manifest.json:remote_loss_records'
print(json.dumps({'event':'cpu_inputs_ready','base_dataset':BASE_REF,
 'increment_dataset':INCREMENT_REF,'experience_dataset':EXPERIENCE_REF,
 'relay_manifest_sha256':sha256(relay_manifest),
 'remote_loss_record_count':len(relay_manifest_data.get('remote_loss_records') or []),
 'remote_loss_record_source':relay_loss_source},sort_keys=True),flush=True)
'''.replace("__FILES__", repr(files))
    prepare = r'''PREP=WORK/'laya-cpu-data-preparation'
CACHE_KEY={'base_ref':BASE_REF,'increment_ref':INCREMENT_REF,
 'relay_manifest_sha256':sha256(relay_manifest),
 'relay_loss_ledger_sha256':relay_loss_ledger_sha256,'decision_interval_minutes':15,
 'horizon_minutes':15,'train_fraction':0.8,'loss_mask_version':1}
marker=PREP/'cache-key.json'
try: cache_matches=json.loads(marker.read_text())==CACHE_KEY
except (OSError,ValueError): cache_matches=False
loss_mask_marker=PREP/'loss-mask.json'
try:
 existing_loss_mask=json.loads(loss_mask_marker.read_text())
 loss_mask_ready=(existing_loss_mask.get('relay_manifest_sha256')==CACHE_KEY['relay_manifest_sha256']
  and existing_loss_mask.get('relay_loss_ledger_sha256')==CACHE_KEY['relay_loss_ledger_sha256']
  and (PREP/'dataset'/'train.jsonl').is_file()
  and existing_loss_mask.get('masked_train_sha256')==sha256(PREP/'dataset'/'train.jsonl')
  and (PREP/'dataset'/'evaluation.jsonl').is_file()
  and existing_loss_mask.get('masked_evaluation_sha256')==sha256(PREP/'dataset'/'evaluation.jsonl'))
except (OSError,ValueError): loss_mask_ready=False
ready=cache_matches and all((PREP/'dataset'/name).is_file()
 for name in ('train.jsonl','evaluation.jsonl','manifest.json')) and loss_mask_ready
if ready:
 print(json.dumps({'event':'prepare_cache_reused','cache_key':CACHE_KEY},sort_keys=True),flush=True)
else:
 shutil.rmtree(PREP,ignore_errors=True)
 command=[sys.executable,str(ROOT/'offline_rl/scripts/laya_market_finetune.py'),
  '--archive-root',str(base),'--additional-archive-root',str(increment),
  '--additional-dataset-ref',INCREMENT_REF,'--output',str(PREP),
  '--prepare-only','--workers','8','--train-fraction','0.8',
  '--decision-interval-minutes','15','--horizon-minutes','15',
  '--fee-bps-each-side','10','--slippage-bps-each-side','5','--edge-bps-round-trip','0']
 print(json.dumps({'event':'cpu_prepare_started','device':'cpu','cache_key':CACHE_KEY},sort_keys=True),flush=True)
 subprocess.run(command,cwd=ROOT,check=True,timeout=7200)
 marker.write_text(json.dumps(CACHE_KEY,sort_keys=True,indent=2)+'\n')
 print(json.dumps({'event':'cpu_prepare_finished'},sort_keys=True),flush=True)
'''
    mask_gaps = r'''losses=relay_manifest_data.get('remote_loss_records')
loss_records_known=(relay_loss_source=='.relay-losses.jsonl' and isinstance(losses,list))
if not loss_records_known: losses=[]
loss_streams={'usdm-funding-mark':60,'usdm-aggtrades':5}
loss_intervals={stream:[] for stream in loss_streams}
unbounded_loss_streams=set()
loss_record_counts=Counter()
for item in losses:
 if not isinstance(item,dict) or item.get('symbol')!='BTCUSDT': continue
 stream=item.get('stream')
 if stream not in loss_streams: continue
 loss_record_counts[stream]+=1
 start=item.get('capture_started_at_ns'); stop=item.get('capture_stopped_at_ns')
 if (not isinstance(start,int) or isinstance(start,bool)
     or not isinstance(stop,int) or isinstance(stop,bool) or start<0 or stop<start):
  unbounded_loss_streams.add(stream); continue
 loss_intervals[stream].append((start//1_000_000,stop//1_000_000))

def loss_reason(row):
 ts=row.get('decision_time_unix_ms')
 if not isinstance(ts,int) or isinstance(ts,bool): return 'invalid_timestamp'
 if not loss_records_known: return 'loss_ledger_unavailable'
 for stream,lookback_minutes in loss_streams.items():
  if stream in unbounded_loss_streams: return 'unbounded_'+stream
  start=ts-lookback_minutes*60_000
  stop=ts+(15*60_000 if stream=='usdm-funding-mark' else 0)
  if any(loss_start<=stop and loss_stop>=start
         for loss_start,loss_stop in loss_intervals[stream]):
   return stream
 return None

def filter_split(name):
 path=PREP/'dataset'/f'{name}.jsonl'
 rows=read_jsonl(path); kept=[]; masked=Counter()
 for row in rows:
  reason=loss_reason(row)
  if reason: masked[reason]+=1
  else: kept.append(row)
 payload=''.join(canonical(row)+'\n' for row in kept).encode('utf-8')
 path.write_bytes(payload)
 return len(rows),len(kept),dict(sorted(masked.items()))

mask_marker=PREP/'loss-mask.json'
try: prior=json.loads(mask_marker.read_text())
except (OSError,ValueError): prior={}
mask_ready=(prior.get('relay_manifest_sha256')==CACHE_KEY['relay_manifest_sha256']
 and prior.get('masked_train_sha256')==sha256(PREP/'dataset'/'train.jsonl')
 and prior.get('masked_evaluation_sha256')==sha256(PREP/'dataset'/'evaluation.jsonl'))
if mask_ready:
 print(json.dumps({'event':'loss_gap_mask_reused','masked_train_sha256':prior['masked_train_sha256'],
  'masked_evaluation_sha256':prior['masked_evaluation_sha256']},sort_keys=True),flush=True)
else:
 raw_train_count,train_count,masked_train=filter_split('train')
 raw_eval_count,eval_count,masked_eval=filter_split('evaluation')
 report_path=PREP/'prepare-report.json'
 report=json.loads(report_path.read_text()) if report_path.is_file() else {}
 report['train_rows']=train_count; report['evaluation_rows']=eval_count
 report['train_label_counts']=dict(sorted(Counter(
  (row.get('expected') or {}).get('target_position')
  for row in read_jsonl(PREP/'dataset'/'train.jsonl')).items()))
 report['evaluation_label_counts']=dict(sorted(Counter(
  (row.get('expected') or {}).get('target_position')
  for row in read_jsonl(PREP/'dataset'/'evaluation.jsonl')).items()))
 report['relay_loss_gap_mask']={'policy':'mask candidate feature/label windows intersecting reported early-discard intervals; never restore or infer missing records',
  'relay_manifest_sha256':CACHE_KEY['relay_manifest_sha256'],
  'relay_loss_ledger_sha256':CACHE_KEY['relay_loss_ledger_sha256'],
  'remote_loss_record_source':relay_loss_source,
  'remote_loss_records_total':len(losses),'loss_records_known':loss_records_known,
  'relevant_loss_records_by_stream':dict(sorted(loss_record_counts.items())),
  'unbounded_loss_streams':sorted(unbounded_loss_streams),
  'raw_train_rows':raw_train_count,'masked_train_rows':raw_train_count-train_count,
  'train_mask_reasons':masked_train,'remaining_train_rows':train_count,
  'raw_evaluation_rows':raw_eval_count,'masked_evaluation_rows':raw_eval_count-eval_count,
  'evaluation_mask_reasons':masked_eval,'remaining_evaluation_rows':eval_count}
 report_path.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
 (PREP/'dataset'/'report.json').write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
 manifest_path=PREP/'dataset'/'manifest.json'
 manifest=json.loads(manifest_path.read_text())
 manifest['report_sha256']=sha256(PREP/'dataset'/'report.json')
 manifest['train_sha256']=sha256(PREP/'dataset'/'train.jsonl')
 manifest['evaluation_sha256']=sha256(PREP/'dataset'/'evaluation.jsonl')
 manifest['loss_mask_version']=1
 manifest_path.write_text(json.dumps(manifest,sort_keys=True,indent=2)+'\n')
 prior={'relay_manifest_sha256':CACHE_KEY['relay_manifest_sha256'],
  'relay_loss_ledger_sha256':CACHE_KEY['relay_loss_ledger_sha256'],
  'masked_train_sha256':sha256(PREP/'dataset'/'train.jsonl'),
  'masked_evaluation_sha256':sha256(PREP/'dataset'/'evaluation.jsonl'),
  'masked_train_rows':raw_train_count-train_count,
  'masked_evaluation_rows':raw_eval_count-eval_count}
 mask_marker.write_text(json.dumps(prior,sort_keys=True,indent=2)+'\n')
 print(json.dumps({'event':'loss_gap_mask_applied',**report['relay_loss_gap_mask']},sort_keys=True),flush=True)
'''
    audit = r'''from collections import Counter

def read_jsonl(path):
 rows=[]
 with path.open(encoding='utf-8') as stream:
  for line_no,line in enumerate(stream,1):
   if not line.strip(): continue
   try: rows.append(json.loads(line))
   except ValueError: audit_errors['invalid_jsonl_rows']+=1
 return rows

audit_errors=Counter()
top_level_outcome_mismatches=Counter()
top_level_field_absences=Counter()
experience_rows=read_jsonl(experience/'paper-trade-decisions.jsonl')
history={}; history_groups={}; duplicate_same=0; conflicting_timestamps=set(); matured_valid=0
for item in experience_rows:
 ts=item.get('decision_time_unix_ms'); source=item.get('source_record')
 if (item.get('record_type')!='paper_trade_decision'
     or item.get('record_validity')!='valid' or item.get('outcome_status')!='matured'
     or not isinstance(ts,int) or isinstance(ts,bool) or not isinstance(source,dict)):
  audit_errors['cumulative_rows_skipped_as_unusable']+=1; continue
 expected=(source.get('expected') or {}).get('target_position')
 outcome=source.get('outcome') or {}; forward=outcome.get('forward_mark_return_bps')
 cost=outcome.get('round_trip_cost_bps')
 if (source.get('decision_time_unix_ms')!=ts or expected not in ('flat','long','short')
     or item.get('source_label')!=expected or not isinstance(forward,(int,float))
     or not isinstance(cost,(int,float)) or not math.isfinite(float(forward))
     or not math.isfinite(float(cost))):
  audit_errors['cumulative_label_or_outcome_invalid']+=1; continue
 if item.get('label_matures_at_unix_ms')!=ts+15*60_000:
  audit_errors['cumulative_maturity_timestamp_mismatch']+=1
 recomputed='long' if forward>cost else 'short' if forward < -cost else 'flat'
 if expected!=recomputed: audit_errors['cumulative_label_recompute_mismatch']+=1
 source_state=source.get('state') or {}
 for field,left,right in (
  ('decision_time',item.get('decision_time_unix_ms'),source.get('decision_time_unix_ms')),
  ('label',item.get('source_label'),expected),
  ('forward_return_bps',item.get('forward_mark_return_bps'),forward),
  ('round_trip_cost_bps',item.get('round_trip_cost_bps'),cost),
  ('market_features',item.get('features'),source_state.get('market_features')),
  ('market_context',item.get('market_context'),source_state.get('market_context')),
  ('questions',item.get('questions'),source.get('questions'))):
  if field=='questions' and 'questions' not in item:
   top_level_field_absences[field]+=1; continue
  if canonical(left)!=canonical(right): top_level_outcome_mismatches[field]+=1
 matured_valid+=1
 history_groups.setdefault(ts,[]).append(item)
 previous=history.get(ts)
 if previous is None: history[ts]=source
 elif canonical(previous)==canonical(source): duplicate_same+=1
 else: conflicting_timestamps.add(ts)

conflict_field_counts=Counter(); conflict_field_timestamp_counts=Counter()
for ts in sorted(conflicting_timestamps):
 group=history_groups.get(ts,[])
 per_field={}
 for item in group:
  for field in ('decision_time_unix_ms','source_label','forward_mark_return_bps',
                'round_trip_cost_bps','market_features','market_context','questions'):
   if field=='decision_time_unix_ms': value=item.get('decision_time_unix_ms')
   elif field=='source_label': value=item.get('source_label')
   elif field in ('forward_mark_return_bps','round_trip_cost_bps'): value=(item.get('source_record',{}).get('outcome') or {}).get(
    'forward_mark_return_bps' if field=='forward_mark_return_bps' else 'round_trip_cost_bps')
   elif field in ('market_features','market_context'): value=(item.get('source_record',{}).get('state') or {}).get(field)
   else: value=(item.get('source_record') or {}).get('questions')
   per_field.setdefault(field,set()).add(canonical(value))
 for field,values in per_field.items():
  if len(values)>1:
   conflict_field_counts[field]+=1; conflict_field_timestamp_counts[field]+=1

raw_conflicting_timestamps=set(conflicting_timestamps)
training_view_path=experience/'laya-training-history-v1.jsonl'
training_view_manifest_path=experience/'training-view-manifest.json'
try: training_view_manifest=json.loads(training_view_manifest_path.read_text())
except (OSError,ValueError): training_view_manifest={}
if not training_view_manifest:
 try: training_view_manifest=(json.loads((experience/'manifest.json').read_text()).get('training_view') or {})
 except (OSError,ValueError): training_view_manifest={}
training_history_source='reconciled_from_source_record'
if training_view_path.is_file():
 canonical_history={}
 for source in read_jsonl(training_view_path):
  ts=source.get('decision_time_unix_ms')
  state=source.get('state') or {}
  if (not isinstance(ts,int) or isinstance(ts,bool)
      or not isinstance(state.get('market_context'),dict)
      or not isinstance(state.get('market_features'),dict)
      or (source.get('expected') or {}).get('target_position') not in ('flat','long','short')):
   audit_errors['canonical_training_view_invalid_rows']+=1; continue
  if ts in canonical_history:
   audit_errors['canonical_training_view_duplicate_timestamps']+=1; continue
  canonical_history[ts]=source
 history=canonical_history
 training_history_source='published_canonical_training_view_v1'

def audit_split(name):
 rows=read_jsonl(PREP/'dataset'/f'{name}.jsonl')
 labels=Counter(); fields=Counter(); label_mismatches=0; bad_features=0
 overlap=0; new_rows=0; timestamp_counts=Counter()
 for row in rows:
  ts=row.get('decision_time_unix_ms'); label=(row.get('expected') or {}).get('target_position')
  outcome=row.get('outcome') or {}; forward=outcome.get('forward_mark_return_bps'); cost=outcome.get('round_trip_cost_bps')
  labels[str(label)]+=1
  if isinstance(ts,int) and not isinstance(ts,bool): timestamp_counts[ts]+=1
  else: audit_errors[f'{name}_invalid_timestamps']+=1; continue
  if (label not in ('flat','long','short') or not isinstance(forward,(int,float))
      or not isinstance(cost,(int,float)) or not math.isfinite(float(forward))
      or not math.isfinite(float(cost))):
   audit_errors[f'{name}_invalid_label_or_outcome']+=1; continue
  recomputed='long' if forward>cost else 'short' if forward < -cost else 'flat'
  if label!=recomputed: label_mismatches+=1
  features=(row.get('state') or {}).get('market_features')
  if not isinstance(features,dict) or not features: bad_features+=1
  previous=history.get(ts)
  if previous is None: new_rows+=1; continue
  overlap+=1
  previous_expected=(previous.get('expected') or {}).get('target_position')
  previous_outcome=previous.get('outcome') or {}
  previous_features=(previous.get('state') or {}).get('market_features')
  for field,left,right in (
   ('label',previous_expected,label),
   ('forward_return_bps',previous_outcome.get('forward_mark_return_bps'),forward),
   ('round_trip_cost_bps',previous_outcome.get('round_trip_cost_bps'),cost),
   ('market_features',previous_features,features),
   ('questions',previous.get('questions'),row.get('questions'))):
   if canonical(left)!=canonical(right): fields[field]+=1
 sorted_ts=sorted(timestamp_counts)
 return {'rows':len(rows),'label_counts':dict(labels),
  'label_recompute_mismatches':label_mismatches,'rows_missing_market_features':bad_features,
  'overlap_with_cumulative':overlap,'new_timestamps':new_rows,
  'overlap_field_mismatches':dict(fields),
  'duplicate_timestamps_within_split':sum(n-1 for n in timestamp_counts.values() if n>1),
  'first_decision_time_unix_ms':sorted_ts[0] if sorted_ts else None,
  'last_decision_time_unix_ms':sorted_ts[-1] if sorted_ts else None,
  'labels':dict(labels)}

raw_train=read_jsonl(PREP/'dataset'/'train.jsonl')
raw_eval=read_jsonl(PREP/'dataset'/'evaluation.jsonl')
all_cumulative_timestamps={row.get('decision_time_unix_ms') for row in experience_rows
 if isinstance(row.get('decision_time_unix_ms'),int) and not isinstance(row.get('decision_time_unix_ms'),bool)}
train_by_time=dict(history)
fresh_train_added=0
for row in raw_train:
 ts=row.get('decision_time_unix_ms')
 if not isinstance(ts,int) or isinstance(ts,bool) or ts in all_cumulative_timestamps: continue
 train_by_time.setdefault(ts,row); fresh_train_added+=1
max_train_ts=max(train_by_time) if train_by_time else None
minimum_evaluation_minute=((max_train_ts+59_999)//60_000+15) if max_train_ts is not None else None
fresh_eval_rows=[]; fresh_eval_overlap=0; fresh_eval_embargoed=0
for row in raw_eval:
 ts=row.get('decision_time_unix_ms')
 if not isinstance(ts,int) or isinstance(ts,bool): continue
 if ts in all_cumulative_timestamps or ts in train_by_time:
  fresh_eval_overlap+=1; continue
 if ts//60_000 < minimum_evaluation_minute:
  fresh_eval_embargoed+=1; continue
 fresh_eval_rows.append(row)
fresh_eval_labels=Counter((row.get('expected') or {}).get('target_position') for row in fresh_eval_rows)

audit={'cumulative_rows':len(experience_rows),'cumulative_matured_valid_rows':matured_valid,
 'cumulative_unique_timestamps':len(history),
 'cumulative_identical_duplicate_rows':duplicate_same,
 'cumulative_conflicting_timestamps':len(raw_conflicting_timestamps),
 'cumulative_conflict_rows':sum(1 for item in experience_rows
  if item.get('decision_time_unix_ms') in raw_conflicting_timestamps),
 'cumulative_conflict_field_timestamp_counts':dict(conflict_field_counts),
 'cumulative_top_level_vs_source_mismatch_fields':dict(top_level_outcome_mismatches),
 'cumulative_top_level_field_absences':dict(top_level_field_absences),
 'cumulative_training_history_source':training_history_source,
 'published_training_view_rows':len(history) if training_history_source=='published_canonical_training_view_v1' else None,
 'published_training_view_manifest':training_view_manifest,
 'cumulative_quality_counts':dict(audit_errors),
 'train':audit_split('train'),'evaluation':audit_split('evaluation')}
audit['fresh_evaluation_after_cumulative_exclusion_and_15m_embargo']={
 'candidate_rows':len(raw_eval),'fresh_train_timestamps_added':fresh_train_added,
 'cumulative_timestamp_exclusions':fresh_eval_overlap,
 'embargo_exclusions':fresh_eval_embargoed,'usable_rows':len(fresh_eval_rows),
 'label_counts':dict(fresh_eval_labels),
 'minimum_evaluation_minute_utc':minimum_evaluation_minute,
 'last_training_timestamp_unix_ms':max_train_ts}
train_last=audit['train']['last_decision_time_unix_ms']; eval_first=audit['evaluation']['first_decision_time_unix_ms']
audit['evaluation_minus_train_gap_ms']=(eval_first-train_last) if isinstance(eval_first,int) and isinstance(train_last,int) else None
audit['minimum_horizon_gap_ms']=15*60_000
print(json.dumps({'event':'field_level_data_audit','audit':audit},ensure_ascii=False,sort_keys=True),flush=True)
'''
    report = r'''report_path=PREP/'prepare-report.json'
if not report_path.is_file(): report_path=PREP/'dataset'/'report.json'
report=json.loads(report_path.read_text()) if report_path.is_file() else {}
manifest_path=PREP/'dataset'/'manifest.json'
summary={'schema':'td_market_data_laya_cpu_preparation','device':'cpu',
 'gpu_enabled':False,'cache_reused':ready,'cache_key':CACHE_KEY,
 'prepared_data_dir':str(PREP/'dataset'),
 'train_rows':report.get('train_rows'),'evaluation_rows':report.get('evaluation_rows'),
 'train_label_counts':report.get('train_label_counts'),
 'evaluation_label_counts':report.get('evaluation_label_counts'),
 'field_level_audit':audit,
 'manifest_sha256':sha256(manifest_path) if manifest_path.is_file() else None}
summary_path=WORK/'laya-cpu-data-preparation-summary.json'
summary_path.write_text(json.dumps(summary,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
print(json.dumps({'event':'cpu_preparation_summary',**summary},ensure_ascii=False,sort_keys=True),flush=True)
'''
    def code(cell_id: str, source: str) -> dict:
        return {"cell_type":"code","id":cell_id,"execution_count":None,
                "metadata":{},"outputs":[],"source":source}
    return {
        "cells":[
            {"cell_type":"markdown","id":"cpu-prep-notes","metadata":{},
             "source":"# CPU 数据准备与缓存\n\n仅在 Kaggle CPU 上构建 Relay 时间切分数据；缓存保存在本 notebook 的 Kaggle 工作区，供同一 live session 重跑复用。模型微调在独立 GPU 项目完成。原始行情和准备产物不下载到本地。\n"},
            {"cell_type":"markdown","id":"cpu-prep-env-heading","metadata":{},"source":"## 1. 输入与 CPU 准备环境\n"},
            code("cpu-prep-environment",setup),
            {"cell_type":"markdown","id":"cpu-prep-run-heading","metadata":{},"source":"## 2. 复用缓存或生成训练/评估切分\n"},
            code("cpu-prepare-relay-data",prepare),
            {"cell_type":"markdown","id":"cpu-loss-mask-heading","metadata":{},"source":"## 3. 将 Relay 明确记录的丢失时段作为缺口遮掩\n"},
            code("cpu-mask-known-loss-gaps",mask_gaps),
            {"cell_type":"markdown","id":"cpu-prep-summary-heading","metadata":{},"source":"## 4. 汇总行数与输入快照\n"},
            code("cpu-field-level-data-audit",audit),
            code("cpu-preparation-summary",report)],
        "metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
        "nbformat":4,"nbformat_minor":5}


def main() -> int:
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',required=True,type=Path)
    args=parser.parse_args()
    slug='laya-cpu-data-preparation'
    target=args.output_dir/slug; target.mkdir(parents=True,exist_ok=True)
    (target/f'{slug}.ipynb').write_text(json.dumps(make_notebook(),ensure_ascii=False,separators=(',',':'))+'\n')
    metadata={'id':f'minglinl99/{slug}','title':'Laya CPU Data Preparation',
     'code_file':f'{slug}.ipynb','language':'python','kernel_type':'notebook',
     'is_private':True,'enable_gpu':False,'enable_tpu':False,'enable_internet':True,
     'keywords':['laya','cpu','data-preparation','cache'],
     'dataset_sources':DATASETS,'kernel_sources':[],
     'competition_sources':[],'model_sources':[]}
    (target/'kernel-metadata.json').write_text(json.dumps(metadata,indent=2)+'\n')
    print(f'prepared {target}')
    return 0


if __name__=='__main__':
    raise SystemExit(main())
