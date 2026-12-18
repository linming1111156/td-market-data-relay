#!/usr/bin/env python3
"""Prepare and audit V1 data on Kaggle. Never trains or evaluates a model."""
import argparse
import bisect
import csv
import json
import math
import subprocess
import sys
from collections import Counter
from pathlib import Path

import laya_v1_market_data as market
import laya_v1_features as features
import laya_v1_replay as replay

M = 60_000
H = 60 * M
DAY = 24 * H
STOP_BPS = 100.0
COST = replay.ExecutionCosts(10.0, 5.0)
RISK = replay.RiskSpec()
FEE = (COST.fee_bps_each_side + COST.slippage_bps_each_side) / 10_000


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


class Funding:
    def __init__(self, path):
        raw = json.loads(path.read_text())
        self.events = {}
        for r in raw:
            t = int(r["fundingTime"])
            rate, price = float(r["fundingRate"]), float(r["markPrice"])
            if (r["symbol"] != "BTCUSDT" or t in self.events or not math.isfinite(rate)
                    or not math.isfinite(price) or price <= 0):
                raise ValueError("invalid or duplicate funding settlement")
            self.events[t] = replay.FundingSettlement(t, rate, price)
        self.times = sorted(self.events)

    def between(self, start, end):
        # Do not assume zero outside known settlement coverage or across a gap.
        if not self.times or start < self.times[0] or end > self.times[-1]:
            return None
        i = bisect.bisect_right(self.times, start)
        j = bisect.bisect_right(self.times, end)
        if any(self.times[k+1] - self.times[k] > 8*H + 1000
               for k in range(max(0, i-1), min(j, len(self.times)-1))):
            return None
        return [self.events[t] for t in self.times[i:j]]

    @staticmethod
    def cash(events, side, quantity):
        return sum(-side * quantity * e.mark_price * e.funding_rate for e in events)


def merge(db, path):
    added = matched = conflicts = invalid = 0
    with path.open(newline="") as f, db:
        for r in csv.DictReader(f):
            try:
                t = int(r["open_time_ms"])
                values = (float(r["open"]), float(r["high"]), float(r["low"]), float(r["close"]),
                          float(r["volume"]), float(r["quote_volume"]), int(r["trades"]),
                          float(r["taker_buy_base"]), float(r["taker_buy_quote"]))
                o, h, l, c, v, q, n, tb, tq = values
                if (t % M or not all(math.isfinite(x) for x in values) or min(o,h,l,c) <= 0
                        or h < max(o,c,l) or l > min(o,c) or min(v,q,n,tb,tq) < 0 or tq > q):
                    raise ValueError()
            except (KeyError, ValueError, TypeError):
                invalid += 1
                continue
            old = db.execute("SELECT open,high,low,close,base_volume,quote_volume,trade_count,"
                             "taker_buy_base,taker_buy_quote,conflict FROM canonical_bars "
                             "WHERE market='usdm' AND open_ms=?", (t,)).fetchone()
            if old:
                matched += 1
                if old[-1] or any(not math.isclose(a,b,rel_tol=1e-9,abs_tol=1e-8)
                                  for a,b in zip(old[:-1], values)):
                    conflicts += 1
                    db.execute("UPDATE canonical_bars SET conflict=1 WHERE market='usdm' AND open_ms=?", (t,))
                continue
            db.execute("INSERT INTO canonical_bars VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                       ("usdm", t, *values, 1, 0, 0))
            added += 1
    return dict(added=added, overlapping=matched, conflicts_masked=conflicts, invalid=invalid)


def load_marks(path):
    marks = {}
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            t = int(r["open_time_ms"])
            o,h,l,c = (float(r[k]) for k in ("open","high","low","close"))
            if (t % M or t in marks or not all(math.isfinite(v) and v > 0 for v in (o,h,l,c))
                    or h < max(o,c,l) or l > min(o,c)):
                raise ValueError("invalid mark candle")
            marks[t] = (o,h,l,c)
    return marks


def complete(bars, marks, start, end):
    return all(t in bars and t in marks for t in range(start, end, M))


def exit_at(bars, start, end, side, entry):
    """Minute OHLC stop approximation; otherwise value at horizon, without a forced close."""
    stop = entry * (1 - side * STOP_BPS / 10_000)
    for t in range(start, end, M):
        b = bars[t]
        if side == 1 and b.low <= stop:
            return t+M, min(b.open, stop), True
        if side == -1 and b.high >= stop:
            return t+M, max(b.open, stop), True
    return end, bars[end-M].close, False


def label_states(t, bars, marks, funding):
    end = t+H
    if not complete(bars, marks, t-M, end) or funding.between(t, end) is None:
        return []
    current = marks[t-M][3]
    state = replay.risk_state(1, 1, 1, RISK)
    notional = replay.size_position_notional(state, STOP_BPS, RISK)

    def value(side, qty, reference, entry_cost, equity, start):
        when, price, stopped = exit_at(bars, t, end, side, reference)
        events = funding.between(t, when)
        if events is None:
            return None
        # Horizon uses a hypothetical exit cost for comparable net values.
        pnl = side*qty*(price-reference) - entry_cost - qty*price*FEE + funding.cash(events,side,qty)
        adverse = max((max(0.0, side*(reference - (marks[u][2] if side == 1 else marks[u][1])))
                       for u in range(start, when, M)), default=0.0)
        return pnl/equity*10_000, qty*adverse/equity*10_000

    values, risk = {"HOLD": 0.0}, {"HOLD": 0.0}
    for side, name in ((1,"LONG"),(-1,"SHORT")):
        entry = bars[t].open
        result = value(side, notional/entry, entry, notional*FEE, 1.0, t)
        if result is None:
            return []
        values[name], risk[name] = result
    rows = [{"position_side": 0, "equity": 1.0, "position_notional": 0.0,
             "entry_price": None, "holding_minutes": 0, "accrued_funding": 0.0,
             "drawdown": 0.0, "values_bps": values, "adverse_bps": risk}]
    # Synthetic open positions are constructed only from the preceding 15 minutes.
    prev = t-15*M
    if not complete(bars, marks, prev, t):
        return rows
    past = funding.between(prev, t)
    if past is None:
        return rows
    for side in (1,-1):
        entry = bars[prev].open
        _, _, stopped = exit_at(bars, prev, t, side, entry)
        if stopped:
            continue
        qty = notional/entry
        accrued = funding.cash(past,side,qty)
        equity = 1-notional*FEE + side*qty*(current-entry) + accrued
        if equity <= 0:
            continue
        peak = 1.0
        for u in range(prev,t,M):
            paid = funding.between(prev,u+M)
            if paid is None:
                peak = None
                break
            peak = max(peak, 1-notional*FEE + side*qty*(marks[u][3]-entry)
                       + funding.cash(paid,side,qty))
        if peak is None:
            continue
        # Existing position has a stop anchored to its original entry.
        when, price, _ = exit_at(bars, t, end, side, entry)
        future = funding.between(t, when)
        if future is None:
            continue
        hold = (side*qty*(price-current) - qty*price*FEE + funding.cash(future,side,qty))/equity*10_000
        close_price = bars[t].open
        close = (side*qty*(close_price-current) - qty*close_price*FEE)/equity*10_000
        adverse = max((max(0.0, side*(current-(marks[u][2] if side == 1 else marks[u][1])))
                       for u in range(t,when,M)), default=0.0) * qty/equity*10_000
        rows.append({"position_side": side, "equity": equity, "position_notional": qty*current,
                     "entry_price": entry, "holding_minutes": 15, "accrued_funding": accrued,
                     "drawdown": max(0.0, 1-equity/peak),
                     "values_bps": {"HOLD": hold, "CLOSE": close},
                     "adverse_bps": {"HOLD": adverse, "CLOSE": 0.0}})
    return rows


def baseline(times, side, bars, marks, funding):
    equity = peak = day_start = 1.0
    day, next_time, max_dd, turnover = None, -1, 0.0, 0.0
    outcomes = []
    for t in times:
        if t < next_time or not complete(bars,marks,t,t+H) or funding.between(t,t+H) is None:
            continue
        if day != t//DAY:
            day, day_start = t//DAY, equity
        state = replay.risk_state(equity,peak,day_start,RISK)
        amount = replay.size_position_notional(state,STOP_BPS,RISK)
        if not amount:
            continue
        entry = bars[t].open
        qty = amount/entry
        when, price, _ = exit_at(bars,t,t+H,side,entry)
        events = funding.between(t,when)
        if events is None:
            continue
        before = equity
        for u in range(t,when,M):
            if day != u//DAY:
                day, day_start = u//DAY, equity
            if u+M == when:
                equity = before + side*qty*(price-entry) - amount*FEE - qty*price*FEE + funding.cash(events,side,qty)
            else:
                paid = [e for e in events if e.timestamp_ms <= u+M]
                equity = before - amount*FEE + side*qty*(marks[u][3]-entry) + funding.cash(paid,side,qty)
            if equity <= 0:
                raise ValueError("baseline equity exhausted")
            peak = max(peak,equity)
            max_dd = max(max_dd,1-equity/peak)
        outcomes.append((equity/before-1)*10_000)
        turnover += (amount+qty*price)/before
        next_time = t+H
    tail = sorted(outcomes)[:max(1,math.ceil(len(outcomes)*0.05))]
    return {"trades": len(outcomes), "net_return_pct": (equity-1)*100,
            "max_drawdown_pct": max_dd*100, "turnover": turnover,
            "worst_5pct_mean_trade_bps": sum(tail)/len(tail) if tail else None}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", action="append", required=True, type=market.parse_root)
    p.add_argument("--backfill", required=True, type=Path)
    p.add_argument("--mark", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    db_path = args.output/"market.sqlite"
    db = market.open_store(db_path)
    try:
        ingest = market.ingest_roots(db,args.root)
        merged = merge(db,args.backfill/"usdm-klines-1m.csv")
        bars = {b.open_ms:b for b in features.load_bars(db,"usdm")}
    finally:
        db.close()
    marks = load_marks(args.mark/"usdm-mark-price-1m.csv")
    funding = Funding(args.backfill/"funding-settlements.json")
    feature_dir = args.output/"features"
    subprocess.run([sys.executable,str(Path(__file__).with_name("laya_v1_features.py")),
                    "--state-db",str(db_path),"--output-dir",str(feature_dir),
                    "--min-valid-fraction","0.5"],check=True)
    splits, validation_times = {}, []
    for split in ("train","validation","sealed_forward"):
        count = Counter()
        winners = Counter()
        first = last = None
        with (feature_dir/f"{split}_features.jsonl").open() as inp, (args.output/f"{split}_labels.jsonl").open("w") as out:
            for line in inp:
                t = json.loads(line)["decision_time_ms"]
                first = t if first is None else first
                last = t
                count["feature_rows"] += 1
                if not complete(bars,marks,t-M,t+H):
                    count["missing_price_or_mark"] += 1
                    continue
                if funding.between(t,t+H) is None:
                    count["unknown_funding"] += 1
                    continue
                count["eligible_decisions"] += 1
                if split == "sealed_forward":
                    continue
                rows = label_states(t,bars,marks,funding)
                if not rows:
                    raise ValueError("eligible decision has no flat state")
                count["state_rows"] += len(rows)
                for row in rows:
                    values = row["values_bps"]
                    legal = {"LONG","SHORT","HOLD"} if row["position_side"] == 0 else {"HOLD","CLOSE"}
                    if set(values) != legal or not all(math.isfinite(x) for x in values.values()):
                        raise ValueError("invalid action values")
                    winner = max(values,key=lambda x:(values[x],x == "HOLD"))
                    winners[f"{row['position_side']}:{winner}"] += 1
                if split == "validation":
                    validation_times.append(t)
                out.write(json.dumps({"decision_time_ms":t,"states":rows},separators=(",",":"),allow_nan=False)+"\n")
        splits[split] = {**count,"first_ms":first,"last_ms":last,"best_actions":dict(winners)}
    for a,b in (("train","validation"),("validation","sealed_forward")):
        if splits[a]["last_ms"] is not None and splits[b]["first_ms"] is not None:
            if splits[a]["last_ms"]+H > splits[b]["first_ms"]:
                raise ValueError("split forward horizons overlap")
    results = {"flat":{"trades":0,"net_return_pct":0.0,"max_drawdown_pct":0.0,"turnover":0.0},
               "long":baseline(validation_times,1,bars,marks,funding),
               "short":baseline(validation_times,-1,bars,marks,funding)}
    report = {"event":"v1_complete_dataset_audit","ingest":ingest["canonical"],"merge":merged,
              "usdm_minutes":len(bars),"mark_minutes":len(marks),"funding_settlements":len(funding.times),
              "splits":splits,"validation_baselines":results,
              "assumptions":{"stop_bps_candidate":STOP_BPS,"fee_bps_per_side":10,"slippage_bps_per_side":5,
                             "risk_per_trade":0.005,"leverage_cap":2,"daily_loss_limit":0.02,
                             "drawdown_soft":0.10,"drawdown_hard":0.15,
                             "funding_max_gap_hours":8,"position_state":"flat or 15-minute synthetic position",
                             "label":"1h net account bps, hypothetical terminal exit cost; stop can exit earlier",
                             "stop":"contract OHLC, gap at open; intraminute order unknown",
                             "baseline":"nonoverlapping 1h trades on validation, minute mark equity",
                             "sealed":"coverage only; no outcome labels or returns calculated",
                             "availability":"historical exchange time; no live receive-time evidence"}}
    write_json(args.output/"dataset-report.json",report)
    print(json.dumps(report,allow_nan=False),flush=True)


if __name__ == "__main__":
    main()
