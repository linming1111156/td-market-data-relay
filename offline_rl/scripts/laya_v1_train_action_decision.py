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
TIME_BLOCK_MS = 2 * 24 * 60 * 60 * 1000


def best_legal_action(values: dict[str, float]) -> int:
    best_value = max(values.values())
    tied = [name for name, value in values.items() if value == best_value]
    if "HOLD" in tied:
        return ACTION_INDEX["HOLD"]
    return ACTION_INDEX[tied[0]]


def pairwise_value_ranking_loss(logits, targets, legal):
    """Train action logits to preserve every non-tied legal target-value ordering."""
    target_delta = targets.unsqueeze(2) - targets.unsqueeze(1)
    logit_delta = logits.unsqueeze(2) - logits.unsqueeze(1)
    pairs = legal.unsqueeze(2) & legal.unsqueeze(1) & (target_delta.abs() > 1e-8)
    losses = nn.functional.softplus(-target_delta.sign() * logit_delta)
    row_counts = pairs.sum(dim=(1, 2))
    return (losses.masked_fill(~pairs, 0.0).sum(dim=(1, 2)) /
            row_counts.clamp_min(1).to(losses.dtype))


class Rows(Dataset):
    def __init__(self, feature_path: Path, label_path: Path, frequency_mode: str = "all"):
        if frequency_mode not in ("all", *FREQUENCIES):
            raise ValueError(f"unknown frequency mode: {frequency_mode}")
        self.frequency_mode = frequency_mode
        features = {}
        with feature_path.open() as stream:
            for line in stream:
                row = json.loads(line)
                features[row["decision_time_ms"]] = row
        self.x, self.masks, self.states = [], [], []
        self.targets, self.legal, self.best_actions, self.position_sides = [], [], [], []
        self.positive_targets, self.positive_legal = [], []
        self.sample_times = []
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
                    if frequency_mode != "all" and name != frequency_mode:
                        continue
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
                position_side = int(state.get("position_side", 0))
                positive_target = np.zeros(2, dtype=np.float32)
                positive_legal = np.zeros(2, dtype=np.bool_)
                if position_side == 0:
                    for action_i, action in enumerate(("LONG", "SHORT")):
                        if action in values:
                            positive_target[action_i] = float(float(values[action]) > 0.0)
                            positive_legal[action_i] = True
                self.x.append(x)
                self.masks.append(masks)
                self.states.append(portfolio)
                self.targets.append(target)
                self.legal.append(legal)
                self.best_actions.append(best_legal_action(values))
                self.position_sides.append(position_side)
                self.positive_targets.append(positive_target)
                self.positive_legal.append(positive_legal)
                self.sample_times.append(int(label["decision_time_ms"]))
        if not self.x:
            raise ValueError(f"no usable rows from {feature_path} / {label_path}")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return (torch.from_numpy(self.x[index]), torch.from_numpy(self.masks[index]),
                torch.from_numpy(self.states[index]), torch.from_numpy(self.targets[index]),
                torch.from_numpy(self.legal[index]), torch.tensor(self.best_actions[index]),
                torch.tensor(self.position_sides[index]),
                torch.from_numpy(self.positive_targets[index]),
                torch.from_numpy(self.positive_legal[index]),
                torch.tensor(self.sample_times[index], dtype=torch.int64))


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
        self.positive_value_head = nn.Sequential(
            nn.Linear(joined, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 2),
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
        values = self.value_head(hidden)
        # In a flat state, HOLD means remaining in cash. Its generated label is
        # exactly 0 bps, so encode this known baseline instead of learning it.
        flat = portfolio[:, 0] == 0
        hold = torch.where(flat, torch.zeros_like(values[:, ACTION_INDEX["HOLD"]]),
                           values[:, ACTION_INDEX["HOLD"]])
        values = torch.cat((values[:, :ACTION_INDEX["HOLD"]], hold.unsqueeze(1),
                            values[:, ACTION_INDEX["HOLD"] + 1:]), dim=1)
        return values, self.decision_head(hidden), self.positive_value_head(hidden)


def majority_baseline(best_actions, position_sides):
    grouped = defaultdict(Counter)
    for action, side in zip(best_actions, position_sides, strict=True):
        grouped[int(side)][int(action)] += 1
    correct = sum(max(counts.values()) for counts in grouped.values())
    return correct / max(len(best_actions), 1), {
        POSITION_NAMES[side]: {ACTION_NAMES[action]: count for action, count in sorted(counts.items())}
        for side, counts in grouped.items()
    }


def binary_rank_metrics(observations):
    positives = sum(label for _, label in observations)
    negatives = len(observations) - positives
    prevalence = positives / max(len(observations), 1)
    base_brier = prevalence * (1.0 - prevalence)
    brier = (sum((probability - label) ** 2 for probability, label in observations) /
             max(len(observations), 1))
    mean_probability = (sum(probability for probability, _ in observations) / max(len(observations), 1))
    if not positives or not negatives:
        return {"roc_auc": None, "average_precision": None, "base_rate_average_precision": prevalence,
                "positive_prevalence": prevalence, "base_rate_brier": base_brier,
                "brier": brier, "mean_probability": mean_probability}
    ordered = sorted(observations, key=lambda row: row[0])
    positive_rank_sum = 0.0
    index = 0
    while index < len(ordered):
        end = index + 1
        while end < len(ordered) and ordered[end][0] == ordered[index][0]:
            end += 1
        average_rank = ((index + 1) + end) / 2.0
        positive_rank_sum += average_rank * sum(label for _, label in ordered[index:end])
        index = end
    auc = (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    descending = sorted(observations, key=lambda row: row[0], reverse=True)
    true_positive = seen = 0
    average_precision = 0.0
    index = 0
    while index < len(descending):
        end = index + 1
        while end < len(descending) and descending[end][0] == descending[index][0]:
            end += 1
        group_positive = sum(label for _, label in descending[index:end])
        true_positive += group_positive
        seen += end - index
        average_precision += (group_positive / positives) * (true_positive / seen)
        index = end
    return {"roc_auc": auc, "average_precision": average_precision,
            "base_rate_average_precision": prevalence, "positive_prevalence": prevalence,
            "base_rate_brier": base_brier, "brier": brier,
            "mean_probability": mean_probability}


def evaluate(model, loader, device):
    model.eval()
    mae_sum = value_count = zero_sum = decision_correct = examples = 0
    pred_actions, target_actions, pred_by_pos, target_by_pos = Counter(), Counter(), defaultdict(Counter), defaultdict(Counter)
    correct_by_pos = Counter()
    decision_value_counts = Counter()
    sign_counts = {name: Counter() for name in ("LONG", "SHORT")}
    sign_observations = {name: [] for name in ("LONG", "SHORT")}
    sign_time_observations = {name: defaultdict(list) for name in ("LONG", "SHORT")}
    first_decision_ms = min(loader.dataset.sample_times)
    sign_brier_sum = sign_bce_sum = sign_count = 0.0
    regret_by_pos = defaultdict(list)
    margin_by_pos = defaultdict(list)
    value_predictions = defaultdict(list)
    value_targets = defaultdict(list)
    with torch.no_grad():
        for x, masks, state, target, legal, best_action, position_side, positive_target, positive_legal, decision_time_ms in loader:
            x, masks, state, target, legal, best_action, position_side, positive_target, positive_legal = (
                v.to(device) for v in (x, masks, state, target, legal, best_action, position_side,
                                       positive_target, positive_legal))
            values, logits, positive_logits = model(x, masks, state)
            mae_sum += ((values - target).abs() * 100.0).masked_select(legal).sum().item()
            value_count += int(legal.sum().item())
            zero_sum += (target.abs() * 100.0).masked_select(legal).sum().item()
            masked_logits = logits.masked_fill(~legal, -1e9)
            pred = masked_logits.argmax(dim=1)
            value_pred = values.masked_fill(~legal, -1e9).argmax(dim=1)
            positive_probs = torch.sigmoid(positive_logits)
            sign_brier_sum += (((positive_probs - positive_target) ** 2) * positive_legal).sum().item()
            sign_bce_sum += (nn.functional.binary_cross_entropy_with_logits(
                positive_logits, positive_target, reduction="none") * positive_legal).sum().item()
            sign_count += int(positive_legal.sum().item())
            decision_correct += int((pred == best_action).sum().item())
            examples += len(best_action)
            for p, y, yh, vpred, qrow, trow, lrow, lmask in zip(
                    position_side.cpu().tolist(), best_action.cpu().tolist(), pred.cpu().tolist(),
                    value_pred.cpu().tolist(), values.cpu().tolist(), target.cpu().tolist(), logits.cpu().tolist(),
                    legal.cpu().tolist(), strict=True):
                pname = POSITION_NAMES[int(p)]
                pred_actions[f"{pname}:{ACTION_NAMES[yh]}"] += 1
                target_actions[f"{pname}:{ACTION_NAMES[y]}"] += 1
                target_by_pos[int(p)][int(y)] += 1
                pred_by_pos[int(p)][int(yh)] += 1
                correct_by_pos[int(p)] += int(y == yh)
                decision_value_counts[f"{pname}:{ACTION_NAMES[yh]}:{ACTION_NAMES[vpred]}"] += 1
                for index, is_legal in enumerate(lmask):
                    if is_legal:
                        key = (int(p), index)
                        value_predictions[key].append(float(qrow[index]) * 100.0)
                        value_targets[key].append(float(trow[index]) * 100.0)
                if yh != vpred:
                    regret_by_pos[int(p)].append(max(0.0, (qrow[vpred]-qrow[yh])*100.0))
                legal_logits = [lrow[i] for i, is_legal in enumerate(lmask) if is_legal]
                legal_logits.sort(reverse=True)
                margin_by_pos[int(p)].append(legal_logits[0]-legal_logits[1] if len(legal_logits)>1 else 0.0)
            for probs, labels, active in zip(positive_probs.cpu().tolist(), positive_target.cpu().tolist(),
                                             positive_legal.cpu().tolist(), strict=True):
                for index, enabled in enumerate(active):
                    if enabled:
                        counts = sign_counts[("LONG", "SHORT")[index]]
                        actual = int(labels[index] >= 0.5)
                        predicted = int(probs[index] >= 0.5)
                        counts["examples"] += 1
                        counts["positive_labels"] += actual
                        counts["predicted_positive"] += predicted
                        counts["true_positive"] += int(actual and predicted)
            for probs, labels, active, timestamp in zip(
                    positive_probs.cpu().tolist(), positive_target.cpu().tolist(), positive_legal.cpu().tolist(),
                    decision_time_ms.tolist(), strict=True):
                block = (int(timestamp) - first_decision_ms) // TIME_BLOCK_MS
                for index, enabled in enumerate(active):
                    if enabled:
                        action = ("LONG", "SHORT")[index]
                        observation = (float(probs[index]), int(labels[index] >= 0.5))
                        sign_observations[action].append(observation)
                        sign_time_observations[action][block].append(observation)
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
    value_calibration = {}
    for (side, action), predictions in value_predictions.items():
        targets = value_targets[(side, action)]
        differences = [p - t for p, t in zip(predictions, targets, strict=True)]
        value_calibration.setdefault(POSITION_NAMES[side], {})[ACTION_NAMES[action]] = {
            "examples": len(predictions),
            "mean_predicted_bps": sum(predictions) / len(predictions),
            "mean_target_bps": sum(targets) / len(targets),
            "mean_bias_bps": sum(differences) / len(differences),
            "mae_bps": sum(abs(d) for d in differences) / len(differences),
        }
    flat_entries = value_calibration.get("FLAT", {})
    flat_open_count = sum(flat_entries.get(a, {}).get("examples", 0) for a in ("LONG", "SHORT"))
    flat_open_mae = (sum(flat_entries[a]["mae_bps"] * flat_entries[a]["examples"]
                         for a in ("LONG", "SHORT") if a in flat_entries) / max(flat_open_count, 1))
    positive_metrics = {}
    for action, counts in sign_counts.items():
        time_blocks = {}
        for block, observations in sorted(sign_time_observations[action].items()):
            time_blocks[str(block)] = {"first_bucket_offset_ms": block * TIME_BLOCK_MS,
                                       "examples": len(observations),
                                       **binary_rank_metrics(observations)}
        positive_metrics[action] = {
            **dict(counts),
            "precision_at_0_5": counts["true_positive"] / max(counts["predicted_positive"], 1),
            "recall_at_0_5": counts["true_positive"] / max(counts["positive_labels"], 1),
            "positive_label_rate": counts["positive_labels"] / max(counts["examples"], 1),
            **binary_rank_metrics(sign_observations[action]),
            "by_contiguous_2_day_validation_block": time_blocks,
        }
    return {"legal_action_mae_bps": mae_sum / max(value_count, 1),
            "zero_value_baseline_mae_bps": zero_sum / max(value_count, 1),
            "decision_match_rate": decision_correct / max(examples, 1),
            "predicted_actions": dict(pred_actions), "target_best_actions": dict(target_actions),
            "decision_vs_value_action_counts": dict(decision_value_counts),
            "position_action_counts": position_accuracy,
            "value_calibration_by_position_and_action": value_calibration,
            "flat_open_value_mae_bps": flat_open_mae,
            "positive_value_brier": sign_brier_sum / max(sign_count, 1),
            "positive_value_bce": sign_bce_sum / max(sign_count, 1),
            "positive_value_examples": int(sign_count),
            "positive_value_classification_at_0_5": positive_metrics,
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
    parser.add_argument("--positive-value-loss-weight", type=float, default=1.0)
    parser.add_argument("--frequency-mode", choices=("all", *FREQUENCIES), default="all")
    parser.add_argument("--position-balanced-decision-loss", action="store_true",
                        help="Average decision cross-entropy across FLAT/LONG/SHORT states equally.")
    parser.add_argument("--decision-value-ranking-loss", action="store_true",
                        help="Train action logits to rank all legal actions by their generated value targets.")
    parser.add_argument("--value-ranking-loss-weight", type=float, default=0.0,
                        help="Add pairwise ranking loss to the action value outputs.")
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
    train = Rows(args.feature_dir/"train_features.jsonl", args.label_dir/"train_labels.jsonl", args.frequency_mode)
    valid = Rows(args.feature_dir/"validation_features.jsonl", args.label_dir/"validation_labels.jsonl", args.frequency_mode)
    generator = torch.Generator().manual_seed(20261219)
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, num_workers=0,
                              generator=generator, pin_memory=True)
    valid_loader = DataLoader(valid, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=True)
    model = ActionDecisionNet().to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    value_criterion = nn.SmoothL1Loss(reduction="none", beta=0.1)
    decision_criterion = nn.CrossEntropyLoss(reduction="none")
    positive_criterion = nn.BCEWithLogitsLoss(reduction="none")
    flat_legal_count = sum(int(mask.sum()) for mask, side in zip(train.legal, train.position_sides, strict=True)
                           if side == 0)
    nonflat_legal_count = sum(int(mask.sum()) for mask, side in zip(train.legal, train.position_sides, strict=True)
                              if side != 0)
    flat_value_loss_weight = nonflat_legal_count / max(flat_legal_count, 1)
    best_positive_brier, best_accuracy, best_epoch, stale = math.inf, -1.0, 0, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        value_loss_total = decision_loss_total = positive_loss_total = 0.0
        value_count = row_count = positive_count = decision_batches = 0
        for x, masks, state, target, legal, best_action, position_side, positive_target, positive_legal, _decision_time_ms in train_loader:
            x, masks, state, target, legal, best_action, position_side, positive_target, positive_legal = (
                v.to(device, non_blocking=True)
                for v in (x, masks, state, target, legal, best_action, position_side,
                          positive_target, positive_legal))
            optimizer.zero_grad(set_to_none=True)
            values, logits, positive_logits = model(x, masks, state)
            masked_logits = logits.masked_fill(~legal, -1e9)
            row_weight = torch.where(position_side == 0,
                                     torch.full_like(position_side, flat_value_loss_weight, dtype=values.dtype),
                                     torch.ones_like(position_side, dtype=values.dtype))
            weighted_legal = legal * row_weight.unsqueeze(1)
            value_loss = (value_criterion(values, target) * weighted_legal).sum() / weighted_legal.sum().clamp_min(1)
            if args.decision_value_ranking_loss:
                decision_rows = pairwise_value_ranking_loss(masked_logits, target, legal)
            else:
                decision_rows = decision_criterion(masked_logits, best_action)
            value_ranking_rows = pairwise_value_ranking_loss(values, target, legal)
            if args.position_balanced_decision_loss:
                group_losses = [decision_rows[position_side == side].mean()
                                for side in (-1, 0, 1) if torch.any(position_side == side)]
                decision_loss = torch.stack(group_losses).mean()
            else:
                decision_loss = decision_rows.mean()
            positive_loss = (positive_criterion(positive_logits, positive_target) * positive_legal).sum() / positive_legal.sum().clamp_min(1)
            loss = (value_loss + args.decision_loss_weight * decision_loss +
                    args.positive_value_loss_weight * positive_loss +
                    args.value_ranking_loss_weight * value_ranking_rows.mean())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            value_loss_total += value_loss.item() * float(weighted_legal.sum().item())
            decision_loss_total += decision_loss.item()
            decision_batches += 1
            positive_loss_total += positive_loss.item() * int(positive_legal.sum().item())
            value_count += float(weighted_legal.sum().item())
            row_count += len(best_action)
            positive_count += int(positive_legal.sum().item())
        metrics = evaluate(model, valid_loader, device)
        row = {"epoch": epoch,
               "train_value_huber_scaled": value_loss_total/max(value_count, 1),
               "train_decision_cross_entropy": decision_loss_total/max(decision_batches, 1),
               "train_positive_value_bce": positive_loss_total/max(positive_count, 1), **metrics}
        history.append(row)
        print(json.dumps({"event": "action_decision_epoch", **row}, sort_keys=True), flush=True)
        if (metrics["positive_value_brier"] < best_positive_brier or
                (metrics["positive_value_brier"] == best_positive_brier and
                 metrics["decision_match_rate"] > best_accuracy)):
            best_positive_brier = metrics["positive_value_brier"]
            best_accuracy = metrics["decision_match_rate"]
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
    train_sign_counts = {}
    for index, action in enumerate(("LONG", "SHORT")):
        labels = [int(target[index] >= 0.5) for target, mask in
                  zip(train.positive_targets, train.positive_legal, strict=True) if mask[index]]
        train_sign_counts[action] = {"examples": len(labels), "positive": sum(labels),
                                     "negative": len(labels) - sum(labels)}
    report = {"schema": "laya_v1_frequency_ablation_positive_value_head_v1", "seed": 20261219,
              "frequency_mode": args.frequency_mode,
              "device": torch.cuda.get_device_name(0), "parameter_count": parameter_count,
              "train_state_rows": len(train), "validation_state_rows": len(valid),
              "train_unique_decision_times": len(train.decision_times),
              "validation_unique_decision_times": len(valid.decision_times),
              "best_epoch": best_epoch, "epochs_run": len(history),
              "best_validation": best_metrics,
              "flat_state_hold_value_anchor_bps": 0.0,
              "flat_value_loss_weight": flat_value_loss_weight,
              "train_flat_legal_value_count": flat_legal_count,
              "train_nonflat_legal_value_count": nonflat_legal_count,
              "train_positive_value_class_counts": train_sign_counts,
              "positive_value_loss_weight": args.positive_value_loss_weight,
              "decision_loss_mode": "+".join(mode for enabled, mode in (
                  (args.position_balanced_decision_loss, "equal_mean_across_FLAT_LONG_SHORT_groups"),
                  (args.decision_value_ranking_loss, "pairwise_generated_value_ranking")) if enabled)
                  or "row_mean",
              "value_ranking_loss_weight": args.value_ranking_loss_weight,
              "checkpoint_selection": "lowest validation flat positive-value Brier score at natural class prevalence; decision match breaks ties",
              "state_conditioned_majority_baseline_match_rate": base_accuracy,
              "majority_baseline_target_counts": base_counts,
              "history": history, "decision_target": "highest rule-generated legal action value; HOLD wins ties",
              "decision_loss_weight": args.decision_loss_weight,
              "illegal_actions_masked_in_training_and_inference": True,
              "sealed_forward": "not loaded or evaluated",
              "objective": "anchored action-value regression, legal best-action classification, and flat LONG/SHORT positive-net classification",
              "stop_loss_bps": 100, "fees_bps_per_side": 10, "slippage_bps_per_side": 5}
    (args.output_dir/"training-report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"event": "action_decision_training_complete",
                      "report": str(args.output_dir/"training-report.json"),
                      "checkpoint": str(args.output_dir/"model.pt"),
                      "parameter_count": parameter_count, "best_epoch": best_epoch,
                      "best_validation": best_metrics,
                      "train_positive_value_class_counts": train_sign_counts,
                      "majority_baseline_match_rate": base_accuracy,
                      "device": report["device"]}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
