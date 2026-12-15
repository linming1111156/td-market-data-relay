#!/usr/bin/env python3
"""Build a Kaggle CPU-only diagnosis of Laya's collapsed output for a selected round."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


DATASET = "minglinl99/laya-market-paper-trade-experience"
GPU_KERNEL = "minglinl99/laya-gpu-finetune"
ROUND = "gpu-recursive-round-v70"
SLUG = "laya-cpu-collapse-diagnosis-v1"


def notebook_source(round_id: str = ROUND) -> str:
    return r'''import hashlib,json,math,subprocess,sys
from collections import Counter,defaultdict
from pathlib import Path

subprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','laya==0.5.0'],check=True)
import inspect,laya.train as laya_train

DATASET_REF=__DATASET__
ROUND=__ROUND__
ROUND_TOKEN=ROUND.replace('-','_')
INPUT=Path('/kaggle/input')

def dataset_root(ref):
 slug=ref.split('/')[-1]
 direct=INPUT/slug
 required=('laya-next-round-training-v1.jsonl','laya-next-round-holdout-v1.jsonl','paper-trade-decisions.jsonl')
 if direct.is_dir() and all((direct/name).is_file() for name in required): return direct
 candidates=[]
 for path in INPUT.rglob('dataset-metadata.json'):
  try: meta=json.loads(path.read_text(encoding='utf-8'))
  except (OSError,ValueError): continue
  if meta.get('id')==ref and all((path.parent/name).is_file() for name in required):
   candidates.append(path.parent)
 if len(candidates)==1: return candidates[0]
 if len(candidates)>1:
  exact=[path for path in candidates if path.name==slug]
  if len(exact)==1: return exact[0]
 partition_roots=[]
 for holdout_path in INPUT.rglob('laya-next-round-holdout-v1.jsonl'):
  root=holdout_path.parent
  if all((root/name).is_file() for name in required): partition_roots.append(root)
 if len(partition_roots)==1: return partition_roots[0]
 raise FileNotFoundError('Kaggle dataset input with matching metadata and partition files is unavailable: '+ref)

def read_jsonl(path):
 with path.open(encoding='utf-8') as stream:
  return [json.loads(line) for line in stream if line.strip()]

def label_from_outcome(row):
 outcome=row.get('outcome') or {}
 forward=outcome.get('forward_mark_return_bps')
 edge=outcome.get('label_threshold_bps')
 if not isinstance(forward,(int,float)) or not isinstance(edge,(int,float)):
  return None
 return 'long' if forward>edge else 'short' if forward < -edge else 'flat'

root=dataset_root(DATASET_REF)
train=read_jsonl(root/'laya-next-round-training-v1.jsonl')
heldout=read_jsonl(root/'laya-next-round-holdout-v1.jsonl')
decisions=read_jsonl(root/'paper-trade-decisions.jsonl')
train_counts=Counter((row.get('expected') or {}).get('target_position') for row in train)
holdout_counts=Counter((row.get('expected') or {}).get('target_position') for row in heldout)
target_mismatches={'train':0,'holdout':0}; unavailable_targets={'train':0,'holdout':0}
question_schemas=Counter(); feature_keys={'train':Counter(),'holdout':Counter()}
feature_numeric=defaultdict(lambda:[0,0.0,0.0,float('inf'),float('-inf')])
for split,rows in (('train',train),('holdout',heldout)):
 for row in rows:
  expected=(row.get('expected') or {}).get('target_position')
  derived=label_from_outcome(row)
  if derived is None: unavailable_targets[split]+=1
  elif derived!=expected: target_mismatches[split]+=1
  state=row.get('state') or {}; features=state.get('market_features') or {}
  if isinstance(features,dict):
   feature_keys[split].update(features.keys())
   if split=='train':
    for key,value in features.items():
     if isinstance(value,(int,float)) and math.isfinite(float(value)):
      stat=feature_numeric[key]; stat[0]+=1; stat[1]+=float(value); stat[2]+=float(value)**2
      stat[3]=min(stat[3],float(value)); stat[4]=max(stat[4],float(value))
  questions=row.get('questions') or {}; target_question=questions.get('target_position')
  schema=json.dumps({'question_keys':sorted(questions.keys()),
    'target_position':target_question},ensure_ascii=False,sort_keys=True,separators=(',',':'))
  question_schemas[schema]+=1

strategy_rows=defaultdict(list)
for row in decisions:
 if ROUND not in (row.get('model_rounds') or []): continue
 truth=row.get('source_label')
 for strategy,result in (row.get('strategies') or {}).items():
  if ROUND_TOKEN not in strategy or not isinstance(result,dict): continue
  probs=result.get('probabilities') or {}
  numeric={str(k):float(v) for k,v in probs.items()
    if isinstance(v,(int,float)) and math.isfinite(float(v))}
  if not numeric: continue
  ordered=sorted(numeric.items(),key=lambda item:item[1],reverse=True)
  strategy_rows[strategy].append({'timestamp':row.get('decision_time_unix_ms'),
   'truth':truth,'action':result.get('action'),'probabilities':numeric,
   'top':ordered[0][0],'margin':ordered[0][1]-(ordered[1][1] if len(ordered)>1 else 0.0),
   'temperature':result.get('temperature')})

branch_summary={}
for strategy,rows in sorted(strategy_rows.items()):
 action_counts=Counter(row['action'] for row in rows); top_counts=Counter(row['top'] for row in rows)
 by_truth={}
 for truth in sorted({row['truth'] for row in rows}):
  subset=[row for row in rows if row['truth']==truth]
  keys=sorted({key for row in subset for key in row['probabilities']})
  by_truth[truth]={'rows':len(subset),
   'mean_probabilities':{key:round(sum(row['probabilities'].get(key,0.0) for row in subset)/len(subset),6) for key in keys},
   'action_counts':dict(sorted(Counter(row['action'] for row in subset).items()))}
 keys=sorted({key for row in rows for key in row['probabilities']})
 branch_summary[strategy]={'rows':len(rows),'action_counts':dict(sorted(action_counts.items())),
  'probability_argmax_counts':dict(sorted(top_counts.items())),
  'action_matches_probability_argmax':sum(row['action']==row['top'] for row in rows),
  'mean_probabilities':{key:round(sum(row['probabilities'].get(key,0.0) for row in rows)/len(rows),6) for key in keys},
  'mean_top_probability_margin':round(sum(row['margin'] for row in rows)/len(rows),6),
  'probabilities_by_actual_label':by_truth}

branch_names=sorted(branch_summary)
pairwise={}
for i,left in enumerate(branch_names):
 for right in branch_names[i+1:]:
  a={row['timestamp']:row for row in strategy_rows[left]}; b={row['timestamp']:row for row in strategy_rows[right]}
  shared=sorted(set(a)&set(b)); keys=sorted({key for ts in shared for key in set(a[ts]['probabilities'])&set(b[ts]['probabilities'])})
  deltas=[abs(a[ts]['probabilities'][key]-b[ts]['probabilities'][key])
   for ts in shared for key in keys]
  pairwise[left+' vs '+right]={'shared_rows':len(shared),
   'same_actions':sum(a[ts]['action']==b[ts]['action'] for ts in shared),
   'mean_absolute_probability_delta':round(sum(deltas)/len(deltas),8) if deltas else None}

feature_summary={}
for key,stat in sorted(feature_numeric.items()):
 n,total,squares,minimum,maximum=stat; mean=total/n
 variance=max(0.0,squares/n-mean*mean)
 feature_summary[key]={'numeric_rows':n,'mean':round(mean,6),'std':round(math.sqrt(variance),6),
  'min':minimum,'max':maximum,'constant':minimum==maximum}

source=inspect.getsource(laya_train.finetune)
relevant=[{'line':i+1,'text':line.strip()} for i,line in enumerate(source.splitlines())
 if any(term in line.lower() for term in ('label','target','weight','loss','class','question','choice','calib'))]
training_helpers={}
for name in ('read_data','items_from_rows','train_model','calibration_records'):
 helper=getattr(laya_train,name,None)
 if not callable(helper):
  training_helpers[name]={'available':False}
  continue
 helper_source=inspect.getsource(helper)
 helper_terms=('state','market','feature','question','choice','label','token','target','loss','optimizer','head','grad')
 training_helpers[name]={'available':True,'module':getattr(helper,'__module__',None),
  'file':inspect.getsourcefile(helper),'signature':str(inspect.signature(helper)),
  'relevant_lines':[{'line':i+1,'text':line.strip()} for i,line in enumerate(helper_source.splitlines())
   if any(term in line.lower() for term in helper_terms)]}
report={'schema':'td_market_data_laya_collapse_diagnosis','version':1,
 'dataset_ref':DATASET_REF,'round':ROUND,
 'train_rows':len(train),'train_label_counts':dict(sorted(train_counts.items())),
 'holdout_rows':len(heldout),'holdout_label_counts':dict(sorted(holdout_counts.items())),
 'label_recompute_mismatches':target_mismatches,'label_recompute_unavailable':unavailable_targets,
 'question_schema_variants':len(question_schemas),
 'feature_key_counts':{split:dict(sorted(counts.items())) for split,counts in feature_keys.items()},
 'numeric_training_feature_summary':feature_summary,
 'branch_predictions':branch_summary,'branch_comparison':pairwise,
 'laya_train_helpers':training_helpers,
 'laya_train_finetune_source':{'file':inspect.getsourcefile(laya_train.finetune),
  'signature':str(inspect.signature(laya_train.finetune)),'relevant_lines':relevant},
 'interpretation':'Diagnostic only. Historical holdout is kept separate from truly future data; no tuning or training is performed.'}
out=Path('/kaggle/working/laya-collapse-diagnosis-v1.json')
out.write_text(json.dumps(report,ensure_ascii=False,sort_keys=True,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'report_path':str(out),'train_rows':len(train),'train_label_counts':dict(sorted(train_counts.items())),
 'holdout_rows':len(heldout),'holdout_label_counts':dict(sorted(holdout_counts.items())),
 'label_recompute_mismatches':target_mismatches,'label_recompute_unavailable':unavailable_targets,
 'question_schema_variants':len(question_schemas),'branch_predictions':branch_summary,
 'branch_comparison':pairwise,'feature_summary':feature_summary,
 'laya_train_helpers':training_helpers,
 'laya_train_finetune_source':report['laya_train_finetune_source']},
 ensure_ascii=False,sort_keys=True),flush=True)
'''.replace('__DATASET__', repr(DATASET)).replace('__ROUND__', repr(round_id))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--round", default=ROUND,
                        help="model evaluation round ID recorded in the cumulative dataset")
    args = parser.parse_args()
    target = args.output_dir / SLUG
    target.mkdir(parents=True, exist_ok=True)
    notebook = {"cells": [
        {"cell_type": "markdown", "id": "collapse-diagnosis-notes", "metadata": {},
         "source": f"# Laya {args.round} prediction-collapse diagnosis\n\n"
         "Read the current cumulative Kaggle dataset and summarize mature labels, target alignment, "
         "feature variation, and saved branch probabilities. This notebook performs no model training.\n"},
        {"cell_type": "code", "id": "diagnose-collapse", "execution_count": None,
         "metadata": {}, "outputs": [], "source": notebook_source(args.round)},
    ], "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5}
    (target / f"{SLUG}.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, separators=(",", ":")) + "\n")
    metadata = {"id": f"minglinl99/{SLUG}", "title": "Laya CPU Collapse Diagnosis v1",
        "code_file": f"{SLUG}.ipynb", "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
        "keywords": ["laya", "diagnostic"], "dataset_sources": [DATASET],
        "kernel_sources": [GPU_KERNEL], "competition_sources": [], "model_sources": []}
    (target / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"prepared {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
