"""Step 4: export the trained model to ONNX so the web app can run it in the browser."""
import argparse
import json

import numpy as np
import onnxruntime as ort
import torch

from common import CLASS_NAMES, CLASSES, IMG_H, IMG_W, MEAN, OUT, STD
from model import make_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="", help="'real' exports the photo-tuned model (best_real.pt)")
    tag = ap.parse_args().tag
    sfx = f"_{tag}" if tag else ""
    model = make_model(pretrained=False)
    model.load_state_dict(torch.load(OUT / f"best{sfx}.pt", map_location="cpu"))
    model.eval()
    x = torch.randn(1, 3, IMG_H, IMG_W)
    path = OUT / f"ekg_model{sfx}.onnx"
    torch.onnx.export(model, x, str(path), input_names=["image"], output_names=["logits"],
                      opset_version=17, dynamo=False)
    # check ONNX output matches PyTorch
    ref = model(x).detach().numpy()
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(None, {"image": x.numpy()})[0]
    print("max difference vs PyTorch:", float(np.abs(ref - got).max()))
    metrics = json.loads((OUT / f"metrics{sfx}.json").read_text()) if (OUT / f"metrics{sfx}.json").exists() else {}
    info = {"classes": CLASSES, "names": CLASS_NAMES, "input": [1, 3, IMG_H, IMG_W], "mean": MEAN, "std": STD,
            "thresholds": metrics.get("thresholds", {c: 0.5 for c in CLASSES}),
            "test_auc": metrics.get("test_auc", {})}
    (OUT / f"model_info{sfx}.json").write_text(json.dumps(info, indent=2))
    print(f"Saved {path} ({path.stat().st_size / 1e6:.1f} MB) and {OUT / f'model_info{sfx}.json'}")


if __name__ == "__main__":
    main()
