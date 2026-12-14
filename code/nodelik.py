"""Likelihood node evidence: posterior of the claimed character under the 62-way
EMNIST-finetuned ResNet-50 head (the same network the base paper uses, but keeping its
classifier layer). For each a_i node: [-log p(c_i | R_i), rank-based margin, entropy,
-log p(c_i | S_i)] ; b_i nodes get zeros.  usage: python nodelik.py DS engine"""
import json, os, sys
import numpy as np, torch, torchvision.models as models
from PIL import Image, ImageFont
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from linegraph_features import segment, to_u8, FONT, WEIGHTS, ROOT as RAW_ROOT, AMCS_ROOT

# EMNIST ByClass order: digits, upper, lower
CH = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
IDX = {c: i for i, c in enumerate(CH)}


def main(ds, engine):
    dev = "cuda"
    m = models.resnet50(weights=None); m.fc = torch.nn.Linear(m.fc.in_features, 62)
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True)); m = m.to(dev).eval()
    man = {r["id"]: r for r in map(json.loads, open(f"{RAW_ROOT}/data/{ds}/manifest.jsonl"))}
    recs = torch.load(f"{AMCS_ROOT}/data/linegraph_{ds}_{engine}.pt", weights_only=False)
    font = ImageFont.truetype(FONT, 48)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out = {}
    for r in recs:
        seg = segment(Image.open(man[r["id"]]["path"]).convert("RGB"), r["claim"], font)
        R, S = seg
        n = len(R)
        assert 2 * n - 1 == len(r["x"]), (r["id"], n, len(r["x"]))
        u8 = np.stack([to_u8(a) for a in R] + [to_u8(a) for a in S])
        x = torch.from_numpy(u8).to(dev).float().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
        with torch.no_grad():
            lp = torch.log_softmax(m((x - mean) / std), -1).cpu().numpy()
        f = np.zeros((2 * n - 1, 4), np.float32)
        for i in range(n):
            c = r["claim"][i] if i < len(r["claim"]) else "?"
            if c in IDX:
                j = IDX[c]
                f[2 * i] = [-lp[i, j], lp[i].max() - lp[i, j], -(np.exp(lp[i]) * lp[i]).sum(), -lp[n + i, j]]
            else:  # character outside the classifier alphabet: neutral evidence + entropy
                f[2 * i] = [0, 0, -(np.exp(lp[i]) * lp[i]).sum(), 0]
        out[r["id"]] = f
    torch.save(out, f"{AMCS_ROOT}/data/nodelik_{ds}_{engine}.pt")
    print(ds, "done", len(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
