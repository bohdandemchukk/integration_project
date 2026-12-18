import argparse
import json
import os
from pathlib import Path


def load(p):
    try:
        return json.loads(Path(p).read_text())
    except Exception:  # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="metrics")
    ap.add_argument("--out", default="metrics/report.md")
    args = ap.parse_args()
    m = Path(args.metrics)

    info = load(m / "model-info.json") or {}
    lat = load(m / "latency.json") or {}
    ver = load(m / "verify.json") or {}
    server = lat.get("server", {})

    summary = {
        "commit": os.getenv("COMMIT", "")[:7],
        "event": os.getenv("EVENT", ""),
        "epochs": os.getenv("EPOCHS", ""),
        "accuracy": info.get("accuracy"),
        "model_size_kb": info.get("model_size_kb"),
        "latency_ms": server,
        "golden_samples": {"passed": ver.get("passed"), "total": ver.get("total")},
    }
    (m / "summary.json").write_text(json.dumps(summary, indent=2))

    g = summary["golden_samples"]
    lines = [
        "# ML pipeline report", "",
        f"- Коміт: `{summary['commit']}`  |  Подія: `{summary['event']}`  |  Епох: {summary['epochs']}",
        "", "| Метрика | Значення |", "|---|---|",
        f"| Accuracy, % | {summary['accuracy']} |",
        f"| Розмір моделі, КБ | {summary['model_size_kb']} |",
        f"| Latency mean / p50 / p95, мс | {server.get('mean')} / {server.get('p50')} / {server.get('p95')} |",
        f"| Еталонні зразки | {g['passed']}/{g['total']} |",
    ]
    if ver.get("results"):
        lines += ["", "## Еталонні зразки", "",
                  "| Зразок | Очікувано | Отримано | Confidence | OK |", "|---|---|---|---|---|"]
        lines += [f"| {r['sample']} | {r['expected']} | {r['got']} | {r['confidence']} | "
                  f"{'✅' if r['ok'] else '❌'} |" for r in ver["results"]]
    Path(args.out).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()