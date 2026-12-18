"""python scripts/benchmark.py --url http://localhost:8000 --n 100 --warmup 10 --out metrics/latency.json"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import requests


def stats(a):
    return {"mean": round(float(a.mean()), 2),
            "p50": round(float(np.percentile(a, 50)), 2),
            "p95": round(float(np.percentile(a, 95)), 2)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--sample", default="samples/yes.wav")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    data = Path(args.sample).read_bytes()
    s = requests.Session()

    def call():
        t0 = time.perf_counter()
        r = s.post(f"{args.url}/predict", files={"file": ("a.wav", data, "audio/wav")})
        r.raise_for_status()
        return (time.perf_counter() - t0) * 1000, r.json()["latency_ms"]

    for _ in range(args.warmup):
        call()
    client, server = map(np.array, zip(*(call() for _ in range(args.n))))

    result = {"n": args.n, "server": stats(server), "client": stats(client)}
    for name in ("server", "client"):
        v = result[name]
        print(f"{name}: mean={v['mean']}  p50={v['p50']}  p95={v['p95']} ms  (n={args.n})")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()