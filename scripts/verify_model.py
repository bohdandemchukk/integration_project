import argparse
import json
import sys
from pathlib import Path

import requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--samples-dir", default="samples")
    ap.add_argument("--expected", default="samples/expected.json")
    ap.add_argument("--out", default="metrics/verify.json")
    args = ap.parse_args()

    expected = json.loads(Path(args.expected).read_text())
    results = []
    for name, want in expected.items():
        data = (Path(args.samples_dir) / name).read_bytes()
        r = requests.post(f"{args.url}/predict", files={"file": (name, data, "audio/wav")})
        r.raise_for_status()
        j = r.json()
        ok = j["label"] == want
        results.append({"sample": name, "expected": want, "got": j["label"],
                        "confidence": j["confidence"], "ok": ok})
        print(f"{'OK  ' if ok else 'FAIL'} {name}: очікувано={want} отримано={j['label']} "
              f"({j['confidence']})")

    passed = sum(r["ok"] for r in results)
    out = {"passed": passed, "total": len(results), "results": results}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(f"Пройдено {passed}/{len(results)}")
    sys.exit(0 if passed == len(results) else 1)


if __name__ == "__main__":
    main()