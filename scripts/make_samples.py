import argparse
import json
import shutil
from pathlib import Path

import torch

from app.config import DATA_DIR
from app.data import SpeechSubset
from app.model import SmallCNN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--data-dir", default=str(DATA_DIR))
    ap.add_argument("--out", default="samples")
    args = ap.parse_args()

    art = Path(args.artifacts)
    classes = json.loads((art / "labels.json").read_text())
    model = SmallCNN(len(classes))
    model.load_state_dict(torch.load(art / "model.pt", map_location="cpu", weights_only=True))
    model.eval()

    ds = SpeechSubset("testing", classes, args.data_dir)
    best = {}
    with torch.no_grad():
        for n in range(len(ds)):
            x, y = ds[n]
            p = torch.softmax(model(x.unsqueeze(0)), dim=1)[0]
            conf = float(p[y])
            if int(p.argmax()) == y and conf > best.get(y, (0, None))[0]:
                best[y] = (conf, Path(ds._walker[n]))

    out = Path(args.out)
    out.mkdir(exist_ok=True)
    expected = {}
    for y, (conf, path) in best.items():
        name = f"{classes[y]}.wav"
        shutil.copy(path, out / name)
        expected[name] = classes[y]
        print(f"{name}: conf={conf:.4f} ({path.name})")
    (out / "expected.json").write_text(json.dumps(expected, indent=2))


if __name__ == "__main__":
    main()