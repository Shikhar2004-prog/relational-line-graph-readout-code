"""Faithful re-implementation of the prior work's 70-d relational line graph
("Reading Between the Characters", NCCI'26) on the new public datasets.

Pipeline as in end_to_end_pipeline.py + GML_FILE_CREATION_PERFECT.py:
  real word -> height 32 (LANCZOS); claim rendered in Arial-metric font (Liberation Sans)
  at size 48 and resized to the real word size; both cut proportionally to the font's
  character widths (real cuts quantised to the 14-column layer3 map of a 224 input).
  Line graph nodes: R_i-S_i and R_i-R_{i+1}; chain edges. Node feature (70-d):
  30+30 cross-entropy stability (ResNet-50 EMNIST-finetuned, softmax of penultimate
  features, 30 augmentations), 7 |dHu|, log1p|dpixels|, CIELAB mean distance, 1-SSIM.
Words where a cut is empty (l >= r) are dropped exactly as in the original (counts differ).
"""
import json, os, sys
from multiprocessing import Pool

import numpy as np
import torch
import torchvision.models as models
import torchvision.transforms as T
from PIL import Image, ImageFont
from skimage.color import rgb2lab
from skimage.measure import moments_central, moments_hu, moments_normalized
from skimage.metrics import structural_similarity as ssim

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# raw benchmark data (manifests, word crops, OCR hypotheses)
ROOT = os.environ.get("RLG_RAW_ROOT", os.path.join(REPO, "raw"))
# working directory for generated graphs and results
AMCS_ROOT = os.environ.get("RLG_ROOT", REPO)
# ResNet-50 fine-tuned on EMNIST (see README)
WEIGHTS = os.environ.get("RLG_RESNET_WEIGHTS", os.path.join(REPO, "weights", "resnet50_emnist_finetuned.pth"))
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
NAUG, HEIGHT, FMAP_W = 30, 32, 14
AUG = T.Compose([T.RandomRotation(degrees=15), T.ColorJitter(brightness=0.4, contrast=0.4),
                 T.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
                 T.RandomPerspective(distortion_scale=0.2, p=0.7)])
CAP = {"train": 2000, "test": 2000}


def segment(real, text, font):
    from PIL import ImageDraw
    w, h = real.size
    rw = max(1, int(HEIGHT * w / h))
    real = real.resize((rw, HEIGHT), Image.LANCZOS)
    l, t, r, b = font.getbbox(text)
    if r - l == 0 or b - t == 0:
        return None
    synth = Image.new("RGB", (r - l, b - t), "white")
    ImageDraw.Draw(synth).text((-l, -t), text, font=font, fill="black")
    synth = synth.resize(real.size, Image.LANCZOS)
    cw = [font.getbbox(c)[2] - font.getbbox(c)[0] for c in text]
    if sum(cw) == 0:
        return None
    prop = np.cumsum(cw) / sum(cw)
    rc = ((prop[:-1] * FMAP_W).astype(int) * (rw / FMAP_W)).astype(int)
    sc = (prop[:-1] * rw).astype(int)
    rb, sb = np.r_[0, rc, rw], np.r_[0, sc, rw]
    R = [real.crop((rb[j], 0, min(rb[j + 1], rw), HEIGHT)) for j in range(len(text)) if rb[j] < min(rb[j + 1], rw)]
    S = [synth.crop((sb[j], 0, min(sb[j + 1], rw), HEIGHT)) for j in range(len(text)) if sb[j] < min(sb[j + 1], rw)]
    if not R or len(R) != len(S):
        return None
    return R, S


def lab8(img):
    """Mean colour in OpenCV's 8-bit LAB encoding (L*255/100, a+128, b+128)."""
    lab = rgb2lab(np.array(img.resize((100, 100)).convert("RGB"))).reshape(-1, 3)
    return np.c_[lab[:, 0] * 255 / 100, lab[:, 1] + 128, lab[:, 2] + 128].mean(0)


def geo(img):
    # cv2-free equivalent of threshold(128, BINARY_INV) + HuMoments on a 0/255 image
    g = np.array(img.convert("L"))
    bi = np.where(g > 128, 0.0, 255.0)
    hu = moments_hu(moments_normalized(moments_central(bi), 3)) if bi.any() else np.zeros(7)
    hu = np.array([-np.copysign(1.0, v) * np.log10(abs(v)) if v != 0 else 0 for v in hu])
    return hu, int(np.count_nonzero(bi))


def handcrafted(a, b):
    h1, p1 = geo(a)
    h2, p2 = geo(b)
    la, lb = lab8(a), lab8(b)
    s = ssim(np.array(a.resize((224, 224)).convert("L")), np.array(b.resize((224, 224)).convert("L")), data_range=255)
    return np.r_[np.abs(h1 - h2), np.log1p(abs(p1 - p2)), np.linalg.norm(la - lb), 1 - s].astype(np.float32)


def to_u8(img):
    return np.array(img.convert("L").resize((224, 224), Image.BILINEAR), dtype=np.uint8)


def prep_word(args):
    """CPU worker; a failure on one word drops that word (counted as not covered)."""
    try:
        return _prep_word(args)
    except Exception:
        return args[0], None


def _prep_word(args):
    """Segment, build pairs, augmentations, hand-crafted features."""
    idx, path, text, seed = args
    torch.manual_seed(seed)
    font = ImageFont.truetype(FONT, 48)
    seg = segment(Image.open(path).convert("RGB"), text, font)
    if seg is None:
        return idx, None
    R, S = seg
    n = len(R)
    pairs = []
    for i in range(n):
        pairs.append((R[i], S[i]))
        if i < n - 1:
            pairs.append((R[i], R[i + 1]))
    imgs, hc = [], []
    for a, b in pairs:  # per pair: A, B, 30 aug(B), 30 aug(A)
        imgs.append(to_u8(a)); imgs.append(to_u8(b))
        imgs += [to_u8(AUG(b.convert("RGB"))) for _ in range(NAUG)]
        imgs += [to_u8(AUG(a.convert("RGB"))) for _ in range(NAUG)]
        hc.append(handcrafted(a, b))
    return idx, (np.stack(imgs), np.stack(hc), n)


def load_resnet(dev):
    m = models.resnet50(weights=None)
    m.fc = torch.nn.Linear(m.fc.in_features, 62)
    m.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    m.fc = torch.nn.Identity()  # penultimate features, as in the original code
    return m.to(dev).eval().half().to(memory_format=torch.channels_last)


@torch.no_grad()
def stability(model, u8, dev):
    x = torch.from_numpy(u8).to(dev).half().div(255).unsqueeze(1).expand(-1, 3, -1, -1)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).half().view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).half().view(1, 3, 1, 1)
    feats = torch.cat([model(((x[i:i + 256] - mean) / std).contiguous(memory_format=torch.channels_last)).float()
                       for i in range(0, len(x), 256)])
    per = 2 + 2 * NAUG
    feats = feats.view(-1, per, feats.shape[-1])
    pA, pB = torch.softmax(feats[:, 0], -1), torch.softmax(feats[:, 1], -1)
    lqB = torch.log_softmax(feats[:, 2:2 + NAUG], -1)
    lqA = torch.log_softmax(feats[:, 2 + NAUG:], -1)
    h1 = -(pA.unsqueeze(1) * lqB).sum(-1)
    h2 = -(pB.unsqueeze(1) * lqA).sum(-1)
    return torch.cat([h1, h2], 1).cpu().numpy()


def main(ds, engine):
    dev = "cuda"
    if ds.startswith("PRINT-"):  # controlled benchmark generated by gen_print.py
        rws = [json.loads(l) for l in open(f"{AMCS_ROOT}/data/print/{ds[6:]}/rows.jsonl")]
        man = {r["id"]: r for r in rws}
        hyp = [{"id": r["id"], "hyp": r["hyp"]} for r in rws]
    else:
        man = {r["id"]: r for r in map(json.loads, open(f"{ROOT}/data/{ds}/manifest.jsonl"))}
        hyp = [json.loads(l) for l in open(f"{ROOT}/data/{ds}/hyp_{engine}.jsonl")]
    rows = []
    for split in ("train", "test"):
        rows += [h for h in hyp if man[h["id"]]["split"] == split and h["hyp"].strip()][:CAP[split]]
    model = load_resnet(dev)
    tasks = [(i, man[h["id"]]["path"], h["hyp"], i) for i, h in enumerate(rows)]
    out = []
    with Pool(48, maxtasksperchild=200) as pool:
        for idx, res in pool.imap_unordered(prep_word, tasks, chunksize=4):
            if res is None:
                continue
            u8, hc, n = res
            st = stability(model, u8, dev)
            x = np.concatenate([st, hc], 1).astype(np.float32)  # (2n-1, 70)
            h = rows[idx]
            out.append({"id": h["id"], "split": man[h["id"]]["split"], "claim": h["hyp"],
                        "gt": man[h["id"]]["gt"], "x": x, "n_chars": n})
    torch.save(out, f"{AMCS_ROOT}/data/linegraph_{ds}_{engine}.pt")
    print(ds, engine, "kept", len(out), "of", len(rows))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
