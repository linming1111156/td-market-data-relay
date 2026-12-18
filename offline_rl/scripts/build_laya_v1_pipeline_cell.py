#!/usr/bin/env python3
"""Build ordered, reusable incremental-data cells in the existing Kaggle notebook."""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
MODULES = (
    ROOT / "offline_rl/scripts/laya_v1_market_data.py",
    ROOT / "offline_rl/scripts/laya_v1_features.py",
    ROOT / "offline_rl/scripts/laya_v1_funding.py",
)
DEFAULT_NOTEBOOK = ROOT / "kaggle/laya-market-action-transformer-v1/laya-market-action-transformer-v1.ipynb"
DEFAULT_METADATA = ROOT / "kaggle/laya-market-action-transformer-v1/kernel-metadata.json"


def bootstrap_source() -> str:
    payloads = {
        path.name: base64.b64encode(path.read_bytes()).decode("ascii")
        for path in MODULES
    }
    payload_json = json.dumps(payloads, ensure_ascii=True, separators=(",", ":"))
    return f'''# Step 1/5 — install the versioned parsers and restore the prior Kaggle cache.
import base64, json, shutil
from pathlib import Path

PAYLOADS = json.loads({payload_json!r})
WORK = Path('/kaggle/working')
SCRIPT_DIR = WORK / 'laya-v1-python'
SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
for name, payload in PAYLOADS.items():
    (SCRIPT_DIR / name).write_bytes(base64.b64decode(payload))

STATE_DB = WORK / 'laya-v1-market-state.sqlite'
if not STATE_DB.exists():
    prior_states = list(Path('/kaggle/input').rglob('laya-v1-market-state.sqlite'))
    if len(prior_states) == 1:
        shutil.copy2(prior_states[0], STATE_DB)
        print(json.dumps({{'event':'incremental_state_cache_restored',
                          'source':str(prior_states[0])}}), flush=True)
    else:
        print(json.dumps({{'event':'incremental_state_cache_not_mounted',
                          'matches':len(prior_states),
                          'action':'initial scan; current Kaggle working cache will be built'}}), flush=True)

print(json.dumps({{'event':'laya_v1_modules_ready',
                  'scripts':[str(SCRIPT_DIR / name) for name in PAYLOADS],
                  'state_db':str(STATE_DB)}}), flush=True)
'''


def ingest_source() -> str:
    return '''# Step 2/5 — parse Spot/USDM captures; cached archives are skipped.
import json, subprocess, sys

roots = [('base', mounted['base']), ('increment', mounted['increment'])]
command = [sys.executable, str(SCRIPT_DIR / 'laya_v1_market_data.py'),
           '--state-db', str(STATE_DB)]
for alias, path in roots:
    command.extend(['--root', f'{alias}={path}'])
subprocess.run(command, check=True)

print(json.dumps({
    'event':'laya_v1_incremental_ingest_cell_complete',
    'archives':'new or changed archives parsed; unchanged archives reused from SQLite',
    'spot':'only valid market_frame/kline rows become bars; control events are counted, not converted to prices',
    'conflicts':'conflicting timestamps remain masked',
    'state_db':str(STATE_DB),
}, ensure_ascii=False), flush=True)
'''


def feature_source() -> str:
    return '''# Step 3/5 — rebuild multi-frequency windows and gap masks from the cached bars.
import json, subprocess, sys
from pathlib import Path

FEATURE_DIR = Path('/kaggle/working/laya-v1-prepared')
subprocess.run([
    sys.executable, str(SCRIPT_DIR / 'laya_v1_features.py'),
    '--state-db', str(STATE_DB), '--output-dir', str(FEATURE_DIR),
    '--lookback-1m', '60', '--lookback-15m', '48',
    '--lookback-1h', '24', '--lookback-4h', '6',
    '--min-valid-fraction', '0.50',
], check=True)

print(json.dumps({
    'event':'laya_v1_feature_and_gap_mask_cell_complete',
    'feature_dir':str(FEATURE_DIR),
    'files':['decision_masks.jsonl','feature_manifest.json',
             'train_features.jsonl','validation_features.jsonl',
             'sealed_forward_features.jsonl'],
    'gap_policy':'no fill or interpolation; missing/incomplete tokens keep null values and false attention masks',
    'split':'chronological 60/20/20 with 1h boundary purge',
    'training':'not started',
}, ensure_ascii=False), flush=True)
'''


def summary_source() -> str:
    return '''# Step 5/5 — print a compact status for this incremental pass.
import json, sqlite3
from collections import Counter
from pathlib import Path

manifest_path = FEATURE_DIR / 'feature_manifest.json'
manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
funding_manifest_path = FEATURE_DIR / 'finalized_funding_manifest.json'
funding_manifest = json.loads(funding_manifest_path.read_text()) if funding_manifest_path.exists() else {}
with sqlite3.connect(STATE_DB) as db:
    archives = db.execute(
        "SELECT source_alias,status,COUNT(*) FROM archive_state GROUP BY source_alias,status"
    ).fetchall()
    markets = db.execute(
        "SELECT market,COUNT(*),SUM(conflict),SUM(duplicate_count) "
        "FROM canonical_bars GROUP BY market ORDER BY market"
    ).fetchall()
print(json.dumps({
    'event':'laya_v1_incremental_pass_summary',
    'archive_states':[dict(source_alias=r[0],status=r[1],count=r[2]) for r in archives],
    'canonical_bars':[dict(market=r[0],timestamps=r[1],conflicts_masked=r[2] or 0,
                           duplicate_captures_collapsed=r[3] or 0) for r in markets],
    'spot_policy':'if Spot has no valid market bars, Spot inputs remain fully masked; no prices are inferred from disconnect events',
    'market_gaps':manifest.get('usdm_minute_gaps'),
    'incomplete_aggregates_masked':manifest.get('incomplete_aggregates_masked'),
    'splits':manifest.get('splits'),
    'usable_windows_by_valid_fraction':manifest.get('usable_windows_by_valid_fraction'),
    'finalized_funding':funding_manifest.get('counts'),
    'funding_api_error_categories':funding_manifest.get('api_error_categories'),
    'funding_api_error_http_statuses':funding_manifest.get('api_error_http_statuses'),
    'legacy_funding_api_error_variants':funding_manifest.get('legacy_api_error_message_variants'),
    'legacy_funding_api_errors_top20':funding_manifest.get('legacy_api_error_messages_top20'),
    'funding_coverage':funding_manifest.get('coverage'),
    'manifest':str(manifest_path),
    'labels_or_training':'not produced',
}, ensure_ascii=False, sort_keys=True), flush=True)
'''


def funding_source() -> str:
    return '''# Step 4/5 — extract verified finalized settlements; missing rows are not imputed.
import json, subprocess, sys

subprocess.run([
    sys.executable, str(SCRIPT_DIR / 'laya_v1_funding.py'),
    '--root', f'base={mounted["base"]}',
    '--root', f'increment={mounted["increment"]}',
    '--output-dir', str(FEATURE_DIR),
], check=True)

funding_manifest = json.loads((FEATURE_DIR / 'finalized_funding_manifest.json').read_text())
print(json.dumps({
    'event':'laya_v1_finalized_funding_cell_complete',
    'accepted_settlements':funding_manifest['counts'].get('settlements_accepted', 0),
    'api_error_categories':funding_manifest.get('api_error_categories'),
    'api_error_http_statuses':funding_manifest.get('api_error_http_statuses'),
    'conflicting_settlements_masked':funding_manifest['counts'].get('settlement_conflict_timestamps_masked', 0),
    'missing_mark_price':funding_manifest['counts'].get('settlements_missing_mark_price', 0),
    'coverage':funding_manifest['coverage'],
    'action_values':'not generated yet',
}, ensure_ascii=False), flush=True)
'''


def code_cell(cell_id: str, source: str) -> dict:
    return {
        "cell_type": "code", "id": cell_id, "execution_count": None,
        "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=DEFAULT_NOTEBOOK)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA)
    args = parser.parse_args()
    notebook = json.loads(args.notebook.read_text(encoding="utf-8"))

    existing = {cell.get("id"): cell for cell in notebook["cells"]}
    mount_cell = existing.get("mount-and-inventory-market-data")
    if mount_cell is None:
        raise SystemExit("existing notebook is missing its market-data mount cell")
    notebook["cells"] = [
        {
            "cell_type": "markdown", "id": "design-purpose", "metadata": {},
            "source": [
                "# Laya V1 — 可复用增量数据片段\n", "\n",
                "先运行“挂载与清点”，再按顺序运行 5 个步骤 cell：准备解析脚本与缓存 → 增量解析 Spot/USDM → 生成缺口遮罩与多频率窗口 → 提取已结算 Funding → 查看摘要。\n",
                "\n",
                "后续同步新数据后，仍在此 notebook 更新数据源版本并运行这些 cell。已处理归档由 Kaggle SQLite 缓存跳过；特征窗口和缺口遮罩从更新后的累计 bar 缓存重新生成。数据留在 Kaggle。本 notebook 不生成交易标签，也不启动训练。\n",
            ],
        },
        mount_cell,
        code_cell("v1-prepare-modules-and-cache", bootstrap_source()),
        code_cell("v1-incremental-spot-usdm-ingest", ingest_source()),
        code_cell("v1-build-features-and-gap-masks", feature_source()),
        code_cell("v1-extract-finalized-funding", funding_source()),
        code_cell("v1-incremental-pass-summary", summary_source()),
    ]
    args.notebook.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
    if args.metadata.exists():
        metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
        metadata["enable_gpu"] = False
        metadata.pop("machine_shape", None)
        args.metadata.write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
                                 encoding="utf-8")
    print(f"wrote 5 ordered reusable data cells to {args.notebook}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
