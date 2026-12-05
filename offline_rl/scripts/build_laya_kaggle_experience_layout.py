#!/usr/bin/env python3
"""Build a Kaggle-only re-layout of the cumulative Laya experience dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
DATASET = "minglinl99/laya-market-paper-trade-experience"
PROJECT = "laya-model-feedback-gpu-recursive-round-v57"


def notebook_source() -> str:
    return r'''import hashlib,json,math,os,shutil,subprocess,sys
from collections import Counter
from pathlib import Path

DATASET_REF=__DATASET__
INPUT=Path('/kaggle/input'); WORK=Path('/kaggle/working')
OUT=WORK/'laya-experience-layout-v1'

def dataset_root(ref):
 slug=ref.split('/')[-1]
 roots=[p for p in INPUT.rglob(slug) if p.is_dir() and p.name==slug]
 if len(roots)==1: return roots[0]
 for path in INPUT.rglob('dataset-metadata.json'):
  try: meta=json.loads(path.read_text())
  except (OSError,ValueError): continue
  if meta.get('id')==ref: return path.parent
 raise FileNotFoundError('Kaggle input mount missing: '+ref)

def digest(path):
 h=hashlib.sha256()
 with path.open('rb') as stream:
  for block in iter(lambda:stream.read(1024*1024),b''): h.update(block)
 return h.hexdigest()

def canonical(value): return json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':'))

root=dataset_root(DATASET_REF)
source_manifest_path=root/'manifest.json'
source_manifest=json.loads(source_manifest_path.read_text(encoding='utf-8'))
source_manifest_sha=digest(source_manifest_path)
decisions_path=root/'paper-trade-decisions.jsonl'
quality_path=root/'quality-events.jsonl'
if OUT.exists(): shutil.rmtree(OUT)
OUT.mkdir(parents=True)
shutil.copy2(decisions_path,OUT/'paper-trade-decisions.jsonl')
shutil.copy2(quality_path,OUT/'quality-events.jsonl')
shutil.copy2(source_manifest_path,OUT/'manifest.json')

# Keep the two source files untouched. The canonical view uses matured real
# outcomes and the verified decision-level context, with one row per timestamp.
groups={}; rejected=Counter(); round_evaluations={}; fresh_round_rows={}; retrospective_rows={}
for line_no,line in enumerate(decisions_path.open(encoding='utf-8'),1):
 if not line.strip(): continue
 try: row=json.loads(line)
 except ValueError: rejected['malformed_json']+=1; continue
 ts=row.get('decision_time_unix_ms'); source=row.get('source_record')
 if (row.get('record_type')!='paper_trade_decision' or row.get('record_validity')!='valid'
     or row.get('outcome_status')!='matured' or not isinstance(ts,int)
     or isinstance(ts,bool) or not isinstance(source,dict)):
  rejected['not_valid_matured_source_row']+=1; continue
 label=(source.get('expected') or {}).get('target_position')
 outcome=source.get('outcome') or {}; forward=outcome.get('forward_mark_return_bps'); cost=outcome.get('round_trip_cost_bps')
 features=row.get('features'); context=row.get('market_context')
 questions=source.get('questions'); state=source.get('state') or {}
 if (label not in ('flat','long','short') or row.get('source_label')!=label
     or not isinstance(forward,(int,float)) or not math.isfinite(float(forward))
     or not isinstance(cost,(int,float)) or not math.isfinite(float(cost))
     or row.get('forward_mark_return_bps')!=forward or row.get('round_trip_cost_bps')!=cost
     or not isinstance(features,dict) or not features
     or state.get('market_features')!=features or not isinstance(questions,dict)
     or not isinstance(context,dict)
     or context.get('schema')!='td_market_data_laya_point_in_time_context_v1'
     or context.get('context_time_unix_ms')!=ts):
  rejected['invalid_or_unverified_training_fields']+=1; continue
 source=dict(source); state=dict(state); state['market_context']=context; state['market_features']=features; source['state']=state
 projection={'timestamp':ts,'features':features,'context':context,
  'questions':source.get('questions'),'expected':source.get('expected'),
  'outcome':source.get('outcome'),'available_targets':state.get('available_targets')}
 groups.setdefault(ts,[]).append((source,projection))
 strategies=row.get('strategies') or {}
 roles=[]
 for strategy,result in strategies.items():
  if not isinstance(result,dict): continue
  role=result.get('evaluation_role')
  if role not in ('fresh_future','historical_retrospective'): continue
  sample_id=row.get('sample_id')
  decision_id=sample_id if isinstance(sample_id,str) and sample_id else hashlib.sha256(canonical(row).encode()).hexdigest()
  entry={'decision_id':decision_id,'decision_time_unix_ms':ts,'sample_id':sample_id,
   'source_label':label,'forward_mark_return_bps':float(forward),
   'round_trip_cost_bps':float(cost),'strategy':strategy,
   'evaluation_role':role,'action':result.get('action'),
   'estimated_net_return_bps':result.get('estimated_net_return_bps'),
   'outcome_class':result.get('outcome_class'),'model_rounds':row.get('model_rounds',[])}
  round_evaluations[(decision_id,strategy)]=entry
  if role=='fresh_future': fresh_round_rows.setdefault(decision_id,{'decision_id':decision_id,'decision_time_unix_ms':ts,
   'sample_id':row.get('sample_id'),'source_label':label,
   'forward_mark_return_bps':float(forward),'round_trip_cost_bps':float(cost),
   'model_rounds':row.get('model_rounds',[]),'strategies':{}})['strategies'][strategy]=entry
  else: retrospective_rows[(decision_id,strategy)]=entry

canonical_rows={}; conflicting=set(); identical_duplicate_rows=0
for ts,items in groups.items():
 unique={canonical(projection):source for source,projection in items}
 if len(unique)>1: conflicting.add(ts); rejected['conflicting_timestamp_groups']+=1; continue
 canonical_rows[ts]=next(iter(unique.values()))
 identical_duplicate_rows+=len(items)-1
ordered_history=[canonical_rows[ts] for ts in sorted(canonical_rows)]
history_cut=max(1,int(len(ordered_history)*0.8))
holdout_rows=ordered_history[history_cut:]
if not holdout_rows and ordered_history: holdout_rows=ordered_history[-1:]
holdout_start=holdout_rows[0]['decision_time_unix_ms'] if holdout_rows else None
historical_train_rows=[row for row in ordered_history[:history_cut]
 if holdout_start is not None and row['decision_time_unix_ms']//60_000+15<=holdout_start//60_000]
if holdout_rows and not historical_train_rows:
 historical_train_rows=ordered_history[:history_cut]
reserved_holdout=[]
fresh_timestamps={row['decision_time_unix_ms'] for row in fresh_round_rows.values()}
for source in holdout_rows:
 row=dict(source); ts=row['decision_time_unix_ms']
 row['evaluation_role']='historical_reserved_for_next_round'
 row['previously_fresh_forward']=ts in fresh_timestamps
 reserved_holdout.append(row)
for name,rows in (
 ('laya-next-round-training-v1.jsonl',historical_train_rows),
 ('laya-next-round-holdout-v1.jsonl',reserved_holdout)):
 with (OUT/name).open('w',encoding='utf-8') as stream:
  for row in rows: stream.write(canonical(row)+'\n')
train_path=OUT/'laya-training-history-v1.jsonl'
with train_path.open('w',encoding='utf-8') as stream:
 for ts in sorted(canonical_rows): stream.write(canonical(canonical_rows[ts])+'\n')
for name,rows in (
 ('laya-evaluation-history-v1.jsonl',[round_evaluations[k] for k in sorted(round_evaluations)]),
 ('laya-fresh-forward-evaluations-v1.jsonl',[fresh_round_rows[k] for k in sorted(fresh_round_rows)]),
 ('laya-historical-retrospective-evaluations-v1.jsonl',[retrospective_rows[k] for k in sorted(retrospective_rows)])):
 with (OUT/name).open('w',encoding='utf-8') as stream:
  for row in rows: stream.write(canonical(row)+'\n')

labels=Counter((row.get('expected') or {}).get('target_position') for row in canonical_rows.values())
files={}
for path in sorted(OUT.iterdir()):
 if path.is_file():
  rows=sum(1 for line in path.open(encoding='utf-8') if line.strip()) if path.suffix=='.jsonl' else None
  files[path.name]={'rows':rows,'sha256':digest(path)}
layout={'schema':'td_market_data_laya_experience_layout','version':1,
 'source_dataset_ref':DATASET_REF,'source_dataset_version':source_manifest.get('dataset_version'),
 'source_manifest_sha256':source_manifest_sha,'training_history_file':'laya-training-history-v1.jsonl',
 'training_history_rows':len(canonical_rows),'training_label_counts':dict(sorted(labels.items())),
 'next_round_training_file':'laya-next-round-training-v1.jsonl',
 'next_round_training_rows':len(historical_train_rows),
 'next_round_holdout_file':'laya-next-round-holdout-v1.jsonl',
 'next_round_holdout_rows':len(reserved_holdout),
 'next_round_holdout_label_counts':dict(sorted(Counter(row['expected']['target_position'] for row in reserved_holdout).items())),
 'next_round_holdout_start_unix_ms':holdout_start,
 'next_round_holdout_end_unix_ms':reserved_holdout[-1]['decision_time_unix_ms'] if reserved_holdout else None,
 'next_round_holdout_previously_fresh_decisions':sum(1 for row in reserved_holdout if row['previously_fresh_forward']),
 'next_round_holdout_role':'historical_reserved; do not describe as new future data',
 'identical_duplicate_rows_collapsed':identical_duplicate_rows,
 'conflicting_timestamp_groups_excluded':len(conflicting),
 'rejected_rows':dict(sorted(rejected.items())),
 'evaluation_ledger_file':'laya-evaluation-history-v1.jsonl',
 'evaluation_strategy_rows':len(round_evaluations),
 'fresh_forward_file':'laya-fresh-forward-evaluations-v1.jsonl',
 'fresh_forward_decision_rows':len(fresh_round_rows),
 'fresh_forward_strategy_rows':sum(len(row['strategies']) for row in fresh_round_rows.values()),
 'historical_retrospective_file':'laya-historical-retrospective-evaluations-v1.jsonl',
 'historical_retrospective_strategy_rows':len(retrospective_rows),
 'semantics':{'training_history':'Canonical mature real outcomes; labels are never model predictions.',
  'fresh_forward':'Only rows explicitly tagged fresh_future by a frozen model evaluation. Existing rows remain historical evidence and are not relabeled fresh.',
  'historical_retrospective':'Prior time-split evaluations; useful for larger diagnostics, not counted as fresh forward holdout.'}}
(OUT/'laya-experience-layout-manifest.json').write_text(json.dumps(layout,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
with (OUT/'manifest.json').open(encoding='utf-8') as stream: manifest=json.load(stream)
manifest['training_view']={'schema':'td_market_data_laya_canonical_training_view','version':1,
 'file':'laya-training-history-v1.jsonl','rows':len(canonical_rows),
 'verified_context_reconciled_rows':sum(1 for ts,rows in groups.items() if ts in canonical_rows),
 'duplicate_rows_collapsed':identical_duplicate_rows,
 'conflicting_timestamp_groups_excluded':len(conflicting),
 'source_manifest_sha256':source_manifest_sha}
manifest['evaluation_layout']={k:v for k,v in layout.items() if k not in ('semantics','rejected_rows')}
manifest.setdefault('files',{})
for name,item in files.items(): manifest['files'][name]=item
layout_manifest_path=OUT/'laya-experience-layout-manifest.json'
manifest['files'][layout_manifest_path.name]={'rows':None,'sha256':digest(layout_manifest_path)}
(OUT/'manifest.json').write_text(canonical(manifest)+'\n',encoding='utf-8')
metadata={'id':DATASET_REF,'title':'Laya Market Paper Trade Experience','licenses':[{'name':'CC0-1.0'}]}
(OUT/'dataset-metadata.json').write_text(canonical(metadata)+'\n',encoding='utf-8')

token=None
try:
 from kaggle_secrets import UserSecretsClient
 token=UserSecretsClient().get_secret('KAGGLE_API_TOKEN')
except Exception: token=os.environ.get('KAGGLE_API_TOKEN')
env=os.environ.copy()
if token: env['KAGGLE_API_TOKEN']=token
cli=shutil.which('kaggle')
if cli is None:
 subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','kaggle'],check=True)
 cli=shutil.which('kaggle')
if cli is None: raise RuntimeError('Kaggle CLI unavailable')
publish=subprocess.run([cli,'datasets','version','-p',str(OUT),'-m',
 'Rebuild existing Laya layout; keep each evaluation decision by ID and role','-r','zip'],
 capture_output=True,text=True,env=env)
result={'status':'published' if publish.returncode==0 else 'publish_failed',
 'dataset_ref':DATASET_REF,'source_manifest_sha256':source_manifest_sha,
 'training_history_rows':len(canonical_rows),'training_label_counts':dict(sorted(labels.items())),
 'next_round_training_rows':len(historical_train_rows),
 'next_round_holdout_rows':len(reserved_holdout),
 'next_round_holdout_label_counts':dict(sorted(Counter(row['expected']['target_position'] for row in reserved_holdout).items())),
 'next_round_holdout_previously_fresh_decisions':sum(1 for row in reserved_holdout if row['previously_fresh_forward']),
 'fresh_forward_decision_rows':len(fresh_round_rows),
 'historical_retrospective_strategy_rows':len(retrospective_rows),
 'evaluation_strategy_rows':len(round_evaluations),
 'identical_duplicate_rows_collapsed':identical_duplicate_rows,
 'conflicting_timestamp_groups_excluded':len(conflicting),
 'rejected_rows':dict(sorted(rejected.items())),
 'manifest_sha256':digest(OUT/'manifest.json'),
 'stdout_tail':publish.stdout[-1200:],'stderr_tail':publish.stderr[-1200:]}
(WORK/'laya-experience-layout-publication.json').write_text(json.dumps(result,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,sort_keys=True),flush=True)
if publish.returncode: raise RuntimeError('Kaggle dataset publication failed: '+publish.stderr[-1200:])
'''.replace('__DATASET__', repr(DATASET))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    target = args.output_dir / PROJECT
    target.mkdir(parents=True, exist_ok=True)
    notebook = {"cells": [
        {"cell_type": "markdown", "id": "experience-layout-notes", "metadata": {},
         "source": "# Rebuild the existing Laya experience dataset layout\n\n"
         "Use the current Kaggle dataset only. Preserve original source records and add a canonical matured training view plus explicit fresh-forward and historical-retrospective evaluation ledgers. This performs no Relay sync and no model training.\n"},
        {"cell_type": "code", "id": "publish-experience-layout", "execution_count": None,
         "metadata": {}, "outputs": [], "source": notebook_source()},
    ], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5}
    (target / f"{PROJECT}.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, separators=(",", ":")) + "\n")
    metadata = {"id": f"minglinl99/{PROJECT}",
        "title": "Laya Model Feedback gpu-recursive-round-v57",
        "code_file": f"{PROJECT}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
        "keywords": [], "dataset_sources": [DATASET], "kernel_sources": [],
        "competition_sources": [], "model_sources": []}
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"prepared {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
