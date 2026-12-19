#!/usr/bin/env python3
"""Fit a small random-initialized V1 action-value model on train/validation only."""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


FREQUENCIES = ("1m", "15m", "1h", "4h")
ACTION_INDEX = {"LONG": 0, "SHORT": 1, "HOLD": 2, "CLOSE": 3}
MAX_TOKENS = 60
PORTFOLIO_FIELDS = 7


class Rows(Dataset):
    def __init__(self, feature_path: Path, label_path: Path):
        features = {}
        with feature_path.open() as stream:
            for line in stream:
                row = json.loads(line)
                features[row["decision_time_ms"]] = row
        self.x, self.masks, self.states, self.targets, self.legal = [], [], [], [], []
        with label_path.open() as stream:
            for line in stream:
                label = json.loads(line)
                feature = features.get(label["decision_time_ms"])
                if feature is None:
                    continue
                for state in label["states"]:
                    x = np.zeros((4, MAX_TOKENS, 8), dtype=np.float32)
                    masks = np.zeros((4, MAX_TOKENS), dtype=np.bool_)
                    for i, name in enumerate(FREQUENCIES):
                        vectors = feature["frequencies"][name]
                        valid = feature["attention_masks"][name]
                        for j, (vector, is_valid) in enumerate(zip(vectors, valid, strict=True)):
                            if is_valid and vector is not None:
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
                    for action, value in state["values_bps"].items():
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
        if not self.x:
            raise ValueError(f"no usable model rows from {feature_path} / {label_path}")

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return (torch.from_numpy(self.x[index]), torch.from_numpy(self.masks[index]),
                torch.from_numpy(self.states[index]), torch.from_numpy(self.targets[index]),
                torch.from_numpy(self.legal[index]))


class ActionValueNet(nn.Module):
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
        self.value_head = nn.Sequential(
            nn.Linear(width * 2, width), nn.GELU(), nn.Dropout(0.1), nn.Linear(width, 4),
        )

    def forward(self, x, masks, portfolio):
        batch = x.shape[0]
        frequency = self.frequency_embedding(
            torch.arange(len(FREQUENCIES), device=x.device).view(1, 4, 1)
        )
        tokens = self.market_projection(x) + frequency
        tokens = tokens.reshape(batch, 4 * MAX_TOKENS, -1)
        valid = masks.reshape(batch, 4 * MAX_TOKENS)
        encoded = self.encoder(tokens, src_key_padding_mask=~valid)
        weights = valid.unsqueeze(-1).to(encoded.dtype)
        pooled = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)
        state = self.state_projection(portfolio)
        return self.value_head(torch.cat((pooled, state), dim=1))


def batch_metrics(pred, target, legal):
    diff = (pred - target).abs() * 100.0
    mae = diff.masked_select(legal).sum().item()
    count = int(legal.sum().item())
    predicted = pred.masked_fill(~legal, -1e6).argmax(dim=1)
    best_scores = target.masked_fill(~legal, -1e6)
    best_value = best_scores.max(dim=1, keepdim=True).values
    tied = best_scores.eq(best_value)
    # When the teacher values tie, prefer HOLD to avoid needless turnover.
    hold_tie = tied[:, 2]
    first_tie = tied.float().argmax(dim=1)
    best = torch.where(hold_tie, torch.full_like(first_tie, 2), first_tie)
    correct = int((predicted == best).sum().item())
    return mae, count, correct, predicted.detach().cpu().tolist()


def evaluate(model, loader, device):
    model.eval()
    mae_sum = count = zero_mae_sum = correct = examples = 0
    predicted_actions = Counter()
    with torch.no_grad():
        for x, masks, state, target, legal in loader:
            x, masks, state, target, legal = (v.to(device) for v in (x, masks, state, target, legal))
            pred = model(x, masks, state)
            mae, n, hit, chosen = batch_metrics(pred, target, legal)
            mae_sum += mae
            count += n
            zero_mae_sum += (target.abs() * 100.0).masked_select(legal).sum().item()
            correct += hit
            examples += len(chosen)
            for index, mask, side in zip(chosen, legal.detach().cpu().tolist(),
                                         state[:,0].detach().cpu().tolist(), strict=True):
                position = "FLAT" if side == 0 else ("LONG" if side > 0 else "SHORT")
                predicted_actions[f"{position}:{('LONG','SHORT','HOLD','CLOSE')[index]}"] += 1
    return {"legal_action_mae_bps": mae_sum / max(count, 1),
            "zero_value_baseline_mae_bps": zero_mae_sum / max(count, 1),
            "best_action_match_rate": correct / max(examples, 1),
            "predicted_best_actions": dict(predicted_actions),
            "examples": examples, "legal_values": count}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feature-dir", required=True, type=Path)
    parser.add_argument("--label-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=256)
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
    train_loader = DataLoader(train, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, generator=generator, pin_memory=True)
    valid_loader = DataLoader(valid, batch_size=args.batch_size, shuffle=False,
                              num_workers=0, pin_memory=True)
    model = ActionValueNet().to(device)
    parameter_count = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.SmoothL1Loss(reduction="none", beta=0.1)
    best_mae, best_epoch, stale = math.inf, 0, 0
    history = []
    for epoch in range(1, args.epochs+1):
        model.train()
        loss_total = values_total = 0.0
        for x, masks, state, target, legal in train_loader:
            x, masks, state, target, legal = (v.to(device, non_blocking=True)
                                               for v in (x, masks, state, target, legal))
            optimizer.zero_grad(set_to_none=True)
            pred = model(x, masks, state)
            loss = (criterion(pred, target) * legal).sum() / legal.sum().clamp_min(1)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            loss_total += loss.item() * int(legal.sum().item())
            values_total += int(legal.sum().item())
        metrics = evaluate(model, valid_loader, device)
        row = {"epoch": epoch, "train_huber_scaled": loss_total/max(values_total,1), **metrics}
        history.append(row)
        print(json.dumps({"event":"action_value_epoch",**row},sort_keys=True),flush=True)
        if metrics["legal_action_mae_bps"] < best_mae:
            best_mae, best_epoch, stale = metrics["legal_action_mae_bps"], epoch, 0
            torch.save({"state_dict":model.state_dict(),"epoch":epoch,
                        "parameter_count":parameter_count,
                        "seed":20261219},args.output_dir/"model.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break
    checkpoint = torch.load(args.output_dir/"model.pt", map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["state_dict"])
    best_metrics = evaluate(model,valid_loader,device)
    report = {"schema":"laya_v1_action_value_training_v1","seed":20261219,
              "device":torch.cuda.get_device_name(0),"parameter_count":parameter_count,
              "train_state_rows":len(train),"validation_state_rows":len(valid),
              "best_epoch":best_epoch,"epochs_run":len(history),
              "best_validation":best_metrics,"history":history,
              "sealed_forward":"not loaded or evaluated",
              "objective":"fit rule-generated legal action values; profitability is not a pass gate",
              "stop_loss_bps":100,"fees_bps_per_side":10,"slippage_bps_per_side":5}
    (args.output_dir/"training-report.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps({"event":"action_value_training_complete",
                      "report":str(args.output_dir/"training-report.json"),
                      "checkpoint":str(args.output_dir/"model.pt"),
                      "parameter_count":parameter_count,"best_epoch":best_epoch,
                      "best_validation":best_metrics,"device":report["device"]},sort_keys=True),flush=True)


if __name__ == "__main__":
    main()
