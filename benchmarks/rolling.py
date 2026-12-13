"""FIFO follow-up on a separate time series. See docs/followup.md."""

import argparse
import hashlib
import json
import random
import time
import urllib.request
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import threadpoolctl
from run import ROOT, call, save, signature, source_hashes

HASH = "2fccf354445d886e7917620b0195db1f3e3e34d5a067a93b844694a4c561255a"


def lock():
    return {
        name: hashlib.sha256((ROOT / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for name in ["benchmarks/rolling.py", "docs/followup.md"]
    }


def data(folder, download):
    item = folder / "374.zip"
    if not item.exists() and download:
        folder.mkdir(exist_ok=True, parents=True)
        url = "https://archive.ics.uci.edu/static/public/374/appliances+energy+prediction.zip"
        with urllib.request.urlopen(url, timeout=90) as h:
            raw = h.read(16 * 1024 * 1024)
        if hashlib.sha256(raw).hexdigest() != HASH:
            raise ValueError("download")
        with item.open("xb") as h:
            h.write(raw)
    if hashlib.sha256(item.read_bytes()).hexdigest() != HASH:
        raise ValueError("checksum")
    with ZipFile(item) as z, z.open("energydata_complete.csv") as h:
        first = h.readline().decode().replace('"', "").strip().split(",")
        if first[3:21] != [a for i in range(1, 10) for a in (f"T{i}", f"RH_{i}")]:
            raise ValueError("headers")
        a = np.loadtxt(h, delimiter=",", quotechar='"', usecols=range(3, 21), dtype=np.float64)
    if a.shape != (19735, 18) or not np.isfinite(a).all():
        raise ValueError("shape or finiteness")
    a = (a - a[:4096].mean(0)) / a[:4096].std(0)
    return (
        np.lib.stride_tricks.sliding_window_view(a.astype("f4"), 12, axis=0)
        .transpose(0, 2, 1)
        .reshape(-1, 216)
    )


def sequences(windows):
    x = windows[np.linspace(0, 4084, 256, dtype="i4")]
    for origin in (4800, 9600, 14400):
        for hop in (6, 36, 144):
            active = np.arange(origin, origin + 768)
            frames = [windows[active]]
            for t in range(23):
                idx = np.arange(t * hop, (t + 1) * hop)
                active[idx % 768] = origin + 768 + idx
                assert np.array_equal(
                    np.sort(active), np.arange(origin + (t + 1) * hop, origin + (t + 1) * hop + 768)
                )
                frames.append(windows[active])
            yield f"fifo-{origin}-{hop}", (x, np.stack(frames), 5, "l2")


def run(folder, out, download):
    if not __debug__ or source_hashes() != json.loads(
        (ROOT / "benchmarks" / "freeze.json").read_text()
    ):
        raise ValueError("main source")
    if lock() != json.loads((ROOT / "benchmarks" / "rolling-v2.json").read_text()):
        raise ValueError("follow-up source")
    if not all(t["num_threads"] == 1 for t in threadpoolctl.threadpool_info()):
        raise ValueError("threads")
    windows = data(folder, download)
    rng = random.Random(84207)
    out.mkdir(parents=True, exist_ok=False)
    for name, args in sequences(windows):
        ref, s = call("stream", args, "direct")
        methods = ["buffer", "reserve", "auto", "mixed", "cache"]
        rec = {
            "name": name,
            "direct_pairs": s["direct"],
            "reference": signature(ref),
            "inputs": signature(args[:2]),
            "methods": {},
            "order": [],
        }
        for i in range(8):
            rng.shuffle(methods)
            if i:
                rec["order"].append(methods.copy())
            for method in methods:
                start = time.perf_counter_ns()
                z, stats = call("stream", args, method)
                dt = (time.perf_counter_ns() - start) * 1.0e-6
                if not np.array_equal(z, ref):
                    raise ArithmeticError((method, i))
                if i == 0:
                    rec["methods"][method] = {"ms": [], "stats": stats}
                else:
                    if stats != rec["methods"][method]["stats"]:
                        raise ArithmeticError("work count changed")
                    rec["methods"][method]["ms"].append(dt)
        if (
            rec["methods"]["buffer"]["stats"]["state_bytes"]
            != rec["methods"]["reserve"]["stats"]["state_bytes"]
        ):
            raise ValueError("different budgets")
        save(out / (name + ".json"), rec)
        print(
            name,
            " ".join("%s %.3f" % (m, np.median(a["ms"])) for m, a in rec["methods"].items()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--download", action="store_true")
    cfg = p.parse_args()
    with threadpoolctl.threadpool_limits(1):
        run(cfg.data, cfg.output, cfg.download)
