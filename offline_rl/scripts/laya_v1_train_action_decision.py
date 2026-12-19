#!/usr/bin/env python3
"""Train V1 legal action values with a separate rule-best-action decision head."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

FREQUENCIES = ("1m", "15m", "1h", "4h")
ACTION_NAMES = ("LONG", "SHORT", "HOLD", "CLOSE")
ACTION_INDEX = {name: i for i, name in enumerate(ACTION_NAMES)}
POSITION_NAMES = {0: "FLAT", 1: "LONG", -1: "SHORT"}
MAX_TOKENS = 60
PORTFOLIO_FIELDS = 7


def best_legal_action(values: dict[str, float]) -> int:
    best_value = max(values.values())
    tied = [name for name, value in values.items() if value == best_value]
    if "HOLD" in tied:
        return ACTION_INDEX["HOLD"]
    return ACTION_INDEX[tied[0]]


class Rows(Dataset):
    def __init__(self, feature_path: Path, label_path: Path):
        features = {}
        with feature_path.open() as stream:
            for line in stream:
                row = json.loads(line)
                features[row["decision_time_ms"]] = row
        self.x, self.masks, self.states = [], [], []
        self.targets, self.legal, self.best_actions, self.position_sides = [], [], [], []
        self.decision_times = set()
        for line in label_path.open():
            label = json.loads(line)
            feature = features.get(label["decision_time_ms"])
            if feature is None:
                continue
            self.decision_times.add(int(label["decision_time_ms"]))
            for state in label["states"]:
                x = np.zeros((4, MAX_TOKENS, 8), dtype=np.float32)
                masks = np.zeros((4, MAX_TOKENS), dtype=np.bool_)
                for i, name in enumerate(FREQUENCIES):
                    for j, (vector, valid) in enumerate(zip(feature["frequencies"][name],
                                                              feature["attention_masks"][name], strict=True)):
                        if valid and vector is not None:
                            x[i, j] = vector
                            masks[i, j] = True
                equity = float(state.get("equity", 1.0))
                notional = float(state.get("position_notional", 0.0))
                portfolio = np.asarray([
                    float(state.get("position_side", 0)),
                    notional / max(equity, 1e-8),
                    float(state.get("holding_minutes", 0)) / 240.0,
                    float(state.get("unrealized_return_bps", 0.0)) / 100.0,
                    float(state.get("accrued_funding_bps", 0.0)) / 100.0,
                    float(state.get("drawdown", 0.0)),
                    equity,
                ], dtype=np.float32)
                target = np.zeros(4, dtype=np.float32)
                legal = np.zeros(4, dtype=np.bool_)
                values = state["values_bps"]
                for action, value in values.items():
                    index = ACTION_INDEX[action]
                    target[index] = float(value) / 100.0
                    legal[index] = True
                if not np.isfinite(x).all() or not np.isfinite(portfolio).all() or not np.isfinite(target).all():
                    raise ValueError("non-finite model input or target")
                if not masks.any() or not legal.any():
                    continue
                self.x.append(x)
                self.masks.append(masks)
                self.states.append(portfolio)
                self.targets.append(target)
                self.legal.append(legal)
                self.best_actions.append(best_legal_action(values))
                self.position_sides.append(int(state.get("position_side", 0)))
        if not self.x:
            raise ValueError(f"no usable rows from {feature_path} / {label_path}")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return (torch.from_numpy(self.x[index]), torch.from_numpy(self.masks[index]),
                torch.from_numpy(self.states[index]), torch.from_numpy(self.targets[index]),
                torch.from_numpy(self.legal[index]), torch.tensor(self.best_actions[index]),
                torch.tensor(self.position_sides[index]))


class ActionDecisionNet(nn.Module):
    def __init__(self, width=64):
        super().__init__()
        self.market_projection = nn.Linear(8, width)
        self.frequency_embedding = nn.Embedding(len(FREQUENCIES), width)
        layer = nn.TransformerEncoderLayer(
            d_model=width, nhead=4, dim_feedforward=128, dropout=0.1,
            batch_first=True, norm_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.state_projection = nn.Sequential(nn.Linear(PORTFOLIO_FIELDS, width), nn.LayerNorm(width), nn.GELU())
        joined = width * 2
        self.value_head = nn.Sequential(
            nn.Linear(joined, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 4),
        )
        self.decision_head = nn.Sequential(
            nn.Linear(joined, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 4),
        )

    def forward(self, x, masks, portfolio):
        batch = x.shape[0]
        frequency = self.frequency_embedding(torch.arange(len(FREQUENCIES), device=x.device).view(1, 4, 1))
        tokens = (self.market_projection(x) + frequency).reshape(batch, 4 * MAX_TOKENS, -1)
        valid = masks.reshape(batch, 4 * MAX_TOKENS)
        encoded = self.encoder(tokens, src_key_padding_mask=~valid)
        weights = valid.unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        state = self.state_projection(portfolio)
        hidden = torch.cat((pooled, state), dim=1)
        return self.value_head(hidden), self.decision_head(hidden)


def majority_baseline(best_actions, position_sides):
    grouped = defaultdict(Counter)
    for action, side in zip(best_actions, position_sides, strict=True):
        grouped[int(side)][int(action)] += 1
    correct = sum(max(counts.values()) for counts in grouped.values())
    return correct / max(len(best_actions), 1), {
        POSITION_NAMES[side]: {ACTION_NAMES[action]: count for action, count in sorted(counts.items())}
        for side, counts in grouped.items()
    }


def evaluate(model, loader, device):
    model.eval()
    mae_sum = value_count = zero_sum = decision_correct = examples = 0
    pred_actions, target_actions, pred_by_pos, target_by_pos = Counter(), Counter(), defaultdict(Counter), defaultdict(Counter)
    correct_by_pos = Counter()
    decision_value_counts = Counter()
    regret_by_pos = defaultdict(list)
    margin_by_pos = defaultdict(list)
    with torch.no_grad():
        for x, masks, state, target, legal, best_action, position_side in loader:
            x, masks, state, target, legal, best_action, position_side = (
                v.to(device) for v in (x, masks, state, target, legal, best_action, position_side))
            values, logits = model(x, masks, state)
            mae_sum += ((values - target).abs() * 100.0).masked_select(legal).sum().item()
            value_count += int(legal.sum().item())
            zero_sum += (target.abs() * 100.0).masked_select(legal).sum().item()
            masked_logits = logits.masked_fill(~legal, -1e9)
            pred = masked_logits.argmax(dim=1)
            value_pred = values.masked_fill(~legal, -1e9).argmax(dim=1)
            decision_correct += int((pred == best_action).sum().item())
            examples += len(best_action)
            for p, y, yh, vpred, qrow, lrow, lmask in zip(
                    position_side.cpu().tolist(), best_action.cpu().tolist(), pred.cpu().tolist(),
                    value_pred.cpu().tolist(), values.cpu().tolist(), logits.cpu().tolist(),
                    legal.cpu().tolist(), strict=True):
                pname = POSITION_NAMES[int(p)]
                pred_actions[f"{pname}:{ACTION_NAMES[yh]}"] += 1
                target_actions[f"{pname}:{ACTION_NAMES[y]}"] += 1
                target_by_pos[int(p)][int(y)] += 1
                pred_by_pos[int(p)][int(yh)] += 1
                correct_by_pos[int(p)] += int(y == yh)
                decision_value_counts[f"{pname}:{ACTION_NAMES[yh]}:{ACTION_NAMES[vpred]}"] += 1
                if yh != vpred:
                    regret_by_pos[int(p)].append(max(0.0, (qrow[vpred]-qrow[yh])*100.0))
                legal_logits = [lrow[i] for i, is_legal in enumerate(lmask) if is_legal]
                legal_logits.sort(reverse=True)
                margin_by_pos[int(p)].append(legal_logits[0]-legal_logits[1] if len(legal_logits)>1 else 0.0)
    position_accuracy = {}
    for side, targets in target_by_pos.items():
        total = sum(targets.values())
        position_accuracy[POSITION_NAMES[side]] = {"examples": total,
            "decision_match_rate": correct_by_pos[side] / max(total, 1),
            "decision_vs_value_disagreement_rate": 1.0-sum(
                n for key, n in decision_value_counts.items() if key.startswith(POSITION_NAMES[side]+":") and
                key.split(":")[1] == key.split(":")[2]) / max(total,1),
            "mean_value_regret_when_decision_head_differs_bps": (
                sum(regret_by_pos[side]) / max(len(regret_by_pos[side]),1)),
            "mean_decision_logit_margin": sum(margin_by_pos[side])/max(len(margin_by_pos[side]),1),
            "target_actions": {ACTION_NAMES[a]: n for a, n in targets.items()},
            "predicted_actions": {ACTION_NAMES[a]: n for a, n in pred_by_pos[side].items()}}
    return {"legal_action_mae_bps": mae_sum / max(value_count, 1),
            "zero_value_baseline_mae_bps": zero_sum / max(value_count, 1),
            "decision_match_rate": decision_correct / max(examples, 1),
            "predicted_actions": dict(pred_actions), "target_best_actions": dict(target_actions),
            "decision_vs_value_action_counts": dict(decision_value_counts),
            "position_action_counts": position_accuracy,
            "examples": examples, "legal_values": value_count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", required=True, type=Path)
    parser.add_argument("--label-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--decision-loss-weight", type=float, default=1.0)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable; this training run requires Kaggle GPU.")
    if args.output_dir.exists():
        raise SystemExit(f"output directory already exists: {args.output_dir}")
    args.output_dir.mkdir(parents=True)
    random.seed(20261219)
    np.random.seed(20261219)
    torch.manual_seed(20261219)
    torch.cuda.manual_seed_all(20261219)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda")
    train = Rows(args.feature_dir/"train_features.jsonl", args.label_dir/"train_labels.jsonl")
    valid = Rows(args.feature_dir/"validation_features.jsonl", args.label_dir/"validation_labels.jsonl")
    generator = torch.Generator().manual_seed(20261219)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              generator=generator, pin_memory=True)
    valid_loader = DataLoader(valid, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    model = ActionDecisionNet().to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    value_criterion = nn.SmoothL1Loss(reduction="none", beta=0.1)
    decision_criterion = nn.CrossEntropyLoss(reduction="none")
    best_accuracy, best_mae, best_epoch, stale = -1.0, math.inf, 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        value_loss_total = decision_loss_total = 0.0
        value_count = row_count = 0
        for x, masks, state, target, legal, best_action, _position_side in train_loader:
            x, masks, state, target, legal, best_action = (
                v.to(device, non_blocking=True) for v in (x, masks, state, target, legal, best_action))
            optimizer.zero_grad(set_to_none=True)
            values, logits = model(x, masks, state)
            masked_logits = logits.masked_fill(~legal, -1e9)
            value_loss = (value_criterion(values, target) * legal).sum() / legal.sum().clamp_min(1)
            decision_loss = decision_criterion(masked_logits, best_action).mean()
            loss = value_loss + args.decision_loss_weight * decision_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            value_loss_total += value_loss.item() * int(legal.sum().item())
            decision_loss_total += decision_loss.item() * len(best_action)
            value_count += int(legal.sum().item())
            row_count += len(best_action)
        metrics = evaluate(model, valid_loader, device)
        row = {"epoch": epoch,
               "train_value_huber_scaled": value_loss_total/max(value_count, 1),
               "train_decision_cross_entropy": decision_loss_total/max(row_count, 1), **metrics}
        history.append(row)
        print(json.dumps({"event": "action_decision_epoch", **row}, sort_keys=True), flush=True)
        if (metrics["decision_match_rate"] > best_accuracy or
                (metrics["decision_match_rate"] == best_accuracy and metrics["legal_action_mae_bps"] < best_mae)):
            best_accuracy = metrics["decision_match_rate"]
            best_mae = metrics["legal_action_mae_bps"]
            best_epoch, stale = epoch, 0
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "parameter_count": parameter_count, "seed": 20261219}, args.output_dir/"model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break
    checkpoint = torch.load(args.output_dir/"model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    best_metrics = evaluate(model, valid_loader, device)
    base_accuracy, base_counts = majority_baseline(valid.best_actions, valid.position_sides)
    report = {"schema": "laya_v1_action_value_plus_decision_head_v1", "seed": 20261219,
              "device": torch.cuda.get_device_name(0), "parameter_count": parameter_count,
              "train_state_rows": len(train), "validation_state_rows": len(valid),
              "train_unique_decision_times": len(train.decision_times),
              "validation_unique_decision_times": len(valid.decision_times),
              "best_epoch": best_epoch, "epochs_run": len(history),
              "best_validation": best_metrics,
              "state_conditioned_majority_baseline_match_rate": base_accuracy,
              "majority_baseline_target_counts": base_counts,
              "history": history, "decision_target": "highest rule-generated legal action value; HOLD wins ties",
              "decision_loss_weight": args.decision_loss_weight,
              "illegal_actions_masked_in_training_and_inference": True,
              "sealed_forward": "not loaded or evaluated",
              "objective": "legal action-value regression plus separate legal best-action classification",
              "stop_loss_bps": 100, "fees_bps_per_side": 10, "slippage_bps_per_side": 5}
    (args.output_dir/"training-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"event": "action_decision_training_complete",
                      "report": str(args.output_dir/"training-report.json"),
                      "checkpoint": str(args.output_dir/"model.pt"),
                      "parameter_count": parameter_count, "best_epoch": best_epoch,
                      "best_validation": best_metrics,
                      "majority_baseline_match_rate": base_accuracy,
                      "device": report["device"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
