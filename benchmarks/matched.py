"""Recompute paired comparisons from recorded medians, without loading native code."""

import argparse
import json
import math
from pathlib import Path
from statistics import geometric_mean, median


def read(folder, name, task, rolling=False):
    r = json.loads((folder / (name + ".json")).read_text(encoding="utf8"))
    if r["name"] != name or (not rolling and r["task"] != task):
        raise ValueError(name)
    methods = r["methods" if rolling else "per_method"]
    field = "ms" if rolling else "times_ms"
    trials = len(r["order"])
    if (rolling and trials != 7) or trials < 3:
        raise ValueError("round count")
    if any(sorted(row) != sorted(methods) for row in r["order"]):
        raise ValueError("order")
    for m in methods.values():
        t = m[field]
        if len(t) != trials or not all(x > 0 and math.isfinite(x) for x in t):
            raise ValueError("invalid timings")
        m["median"] = median(t)
    return methods


def compare(records, old, new):
    ratios = {}
    for name, methods in records.items():
        a, b = methods[old], methods[new]
        if old in ("delta", "reserve"):
            for key in ("width", "state_bytes"):
                if a["stats"][key] != b["stats"][key]:
                    raise ValueError((name, key, "inconsistent storage"))
        ratios[name] = a["median"] / b["median"]
    counters = {
        metric: {m: sum(r[m]["stats"][metric] for r in records.values()) for m in [old, new]}
        for metric in ("direct", "pairs")
    }
    return {
        "gm": geometric_mean(ratios.values()),
        "wins": sum(x > 1 for x in ratios.values()),
        "n": len(ratios),
        "range": [min(ratios.values()), max(ratios.values())],
        "ratios": ratios,
        **counters,
    }


def summarize(main, rolling):
    lloyd, streams, fifo = {}, {}, {}
    for source, groups in {"digits": (128, 384), "mfeat": (64, 192), "gas": (170, 512)}.items():
        for k in groups:
            name = f"{source}-km{k}"
            lloyd[name] = read(main, name, "lloyd")
        for case in ("knn1", "knn5", "mips5", "mips10", "churn25", "churn60", "burst"):
            name = source + "-" + case
            streams[name] = read(main, name, "stream")
    for origin in (4800, 9600, 14400):
        for stride in (6, 36, 144):
            name = f"fifo-{origin}-{stride}"
            fifo[name] = read(rolling, name, "stream", True)
    result = {}
    for label, group in [("lloyd", lloyd), ("streams", streams), ("fifo", fifo)]:
        pairs = [("delta", "guard")] if label != "fifo" else []
        if label != "lloyd":
            pairs += [(m, "buffer") for m in ("reserve", "cache", "mixed")]
        for old, new in pairs:
            result[f"{label}_{old}_over_{new}"] = compare(group, old, new)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("main", type=Path)
    p.add_argument("rolling", type=Path)
    args = p.parse_args()
    print(json.dumps(summarize(args.main, args.rolling), indent=2, allow_nan=False))
