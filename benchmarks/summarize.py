"""Recompute every ratio from the raw interleaved timings."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from run import METHODS, save, source_hashes


def gmean(xs):
    return float(math.exp(sum(math.log(x) for x in xs) / len(xs)))


def summarize(folder, output):
    meta = json.loads((folder / "environment.json").read_text())
    if meta["source"] != source_hashes():
        raise ValueError("source mismatch")
    tables = []
    groups = {}
    pairs = 0
    timings = 0
    for f in sorted(folder.glob("*.json")):
        if f.name == "environment.json":
            continue
        v = json.loads(f.read_text())
        if v["name"] != f.stem:
            raise ValueError(f)
        task = v["task"]
        methods = v["per_method"]
        if len(v["order"]) != meta["rounds"] or not all(
            sorted(p) == sorted(METHODS[task]) for p in v["order"]
        ):
            raise ValueError("bad method order")
        times = {}
        for m in METHODS[task]:
            t = methods[m]["times_ms"]
            if len(t) != meta["rounds"] or min(t) <= 0 or not np.isfinite(t).all():
                raise ValueError(f)
            times[m] = float(np.median(t))
            timings += len(t)
        best = min((m for m in METHODS[task] if m != "auto"), key=times.get)
        s = methods["auto"]["stats"]
        route = s["route"]
        if s.get("width"):
            route += str(s["width"])
        before = {"quantile": "witness", "stream": "reserve", "lloyd": "delta"}[task]
        row = {
            "name": f.stem,
            "task": task,
            "route": route,
            "best_fixed": best,
            "auto_ms": times["auto"],
            "best_ms": times[best],
            "full_ms": times["mixed"],
            "previous_ms": times[before],
            "ratio_to_best": times["auto"] / times[best],
            "vs_full": times["mixed"] / times["auto"],
            "vs_previous": times[before] / times["auto"],
            "pairs": s["pairs"],
            "direct": s["direct"],
            "state_bytes": s.get("state_bytes", ""),
            "resets": s.get("adaptive_resets", ""),
        }
        tables.append(row)
        groups.setdefault(task, []).append(times)
        pairs += v["direct_pairs"]
    if len(tables) != 42 or len({a["name"] for a in tables}) != 42:
        raise ValueError("expected 42 distinct cases")
    output.mkdir(exist_ok=False, parents=True)
    with (output / "cases.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(tables[0]))
        writer.writeheader()
        writer.writerows(tables)
    summary = {"cases": len(tables), "timings": timings, "direct_pairs": pairs}
    for task in ["all", "lloyd", "stream", "quantile", "real", "stress"]:
        rows = [
            r
            for r in tables
            if task in ("all", r["task"], "stress" if r["name"].startswith("stress-") else "real")
        ]
        ratio = [r["ratio_to_best"] for r in rows]
        rec = {
            "n": len(rows),
            "gm_vs_full": gmean([r["vs_full"] for r in rows]),
            "gm_vs_previous": gmean([r["vs_previous"] for r in rows]),
            "gm_ratio": gmean(ratio),
            "p90_ratio": float(np.percentile(ratio, 90)),
            "max_ratio": max(ratio),
            "slower_than_full": sum(r["vs_full"] < 1 for r in rows),
            "within_15pct": sum(v <= 1.15 for v in ratio),
        }
        if task in groups:
            rec["gm_vs_each_fixed"] = {
                m: gmean([t[m] / t["auto"] for t in groups[task]])
                for m in METHODS[task]
                if m != "auto"
            }
        summary[task] = rec
    summary["diagnostic_pass"] = (
        summary["all"]["gm_ratio"] <= 1.15 and summary["all"]["p90_ratio"] <= 1.35
    )
    save(output / "overview.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    summarize(args.runs, args.output)
