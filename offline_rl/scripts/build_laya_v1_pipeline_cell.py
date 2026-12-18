#!/usr/bin/env python3
"""Embed the reusable V1 Python modules into the existing Kaggle notebook.

The generated cell runs CPU-only incremental archive ingestion and feature-window
preparation. It does not create a notebook project and does not train a model.
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODULES = (
    ROOT / "offline_rl/scripts/laya_v1_market_data.py",
    ROOT / "offline_rl/scripts/laya_v1_features.py",
)
DEFAULT_NOTEBOOK = ROOT / "kaggle/laya-market-action-transformer-v1/laya-market-action-transformer-v1.ipynb"
DEFAULT_METADATA = ROOT / "kaggle/laya-market-action-transformer-v1/kernel-metadata.json"


def runner_source() -> str:
    payloads = {
        path.name: base64.b64encode(path.read_bytes()).decode("ascii")
        for path in MODULES
    }
    payload_json = json.dumps(payloads, ensure_ascii=True, separators=(",", ":"))
    return f'''import base64, json, shutil, subprocess, sys
from pathlib import Path

PAYLOADS = json.loads({payload_json!r})
WORK = Path('/kaggle/working')
SCRIPT_DIR = WORK / 'laya-v1-python'
SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
for name, payload in PAYLOADS.items():
    (SCRIPT_DIR / name).write_bytes(base64.b64decode(payload))

STATE_DB = WORK / 'laya-v1-market-state.sqlite'
if not STATE_DB.exists():
    old_states = sorted(Path('/kaggle/input').rglob('laya-v1-market-state.sqlite'))
    if len(old_states) == 1:
        shutil.copy2(old_states[0], STATE_DB)
        print(json.dumps({{'event':'incremental_state_cache_restored','source':str(old_states[0])}}), flush=True)
    else:
        print(json.dumps({{'event':'incremental_state_cache_not_mounted','matches':len(old_states),
                          'action':'initial archive scan; no local copy'}}), flush=True)

roots = [
    ('base', mounted['base']),
    ('increment', mounted['increment']),
]
ingest_cmd = [sys.executable, str(SCRIPT_DIR/'laya_v1_market_data.py'),
              '--state-db', str(STATE_DB)]
for alias, path in roots:
    ingest_cmd += ['--root', f'{{alias}}={{path}}']
subprocess.run(ingest_cmd, check=True)

FEATURE_DIR = WORK / 'laya-v1-prepared'
subprocess.run([
    sys.executable, str(SCRIPT_DIR/'laya_v1_features.py'),
    '--state-db', str(STATE_DB), '--output-dir', str(FEATURE_DIR),
    '--lookback-1m', '60', '--lookback-15m', '48',
    '--lookback-1h', '24', '--lookback-4h', '6',
    '--min-valid-fraction', '0.50',
], check=True)
print(json.dumps({{'event':'laya_v1_incremental_pipeline_complete',
                   'state_db':str(STATE_DB),'feature_dir':str(FEATURE_DIR),
                   'spot_features':'disabled; source archives contain control events only',
                   'labels':'not generated','training':'not started'}}), flush=True)
'''


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))
    source = runner_source()
    code_cell = {
        "cell_type": "code", "id": "v1-incremental-pipeline", "execution_count": None,
        "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True),
    }
    while len(notebook["cells"]) < 3:
        notebook["cells"].append({"cell_type":"code","id":f"v1cell{len(notebook['cells'])}",
                                  "execution_count":None,"metadata":{},"outputs":[],"source":[]})
    notebook["cells"][2] = code_cell
    notebook["cells"][0]["source"] = [
        "# Laya V1 — 可复用增量数据与特征窗口\n", "\n",
        "此 CPU-only cell 将本地版本控制的 Python 模块嵌入现有 Kaggle notebook：增量读取新归档、维护 SQLite 状态缓存、屏蔽 Spot 缺失数据和 USDM 行情缺口、生成多频率特征窗口与 60/20/20 时间切分。\n",
        "\n",
        "后续同步后只需更新 Kaggle 数据源并重新运行；挂载旧的 SQLite 输出可跳过已处理归档。此步骤不生成成本标签、不做回放、不训练模型。\n",
    ]
    for index, cell in enumerate(notebook["cells"]):
        cell.setdefault("id", f"v1cell{index}")
    args.notebook.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
    if args.metadata.exists():
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        metadata["enable_gpu"] = False
        metadata.pop("machine_shape", None)
        args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(f"embedded {len(MODULES)} Python modules in {args.notebook}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
