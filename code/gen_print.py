"""PRINT-LR: a controlled, reproducible low-resolution printed-word benchmark.

Words (public-dataset vocabulary) are typeset in a chosen font, degraded to mimic a
low-DPI scan (down-sampling, blur, sensor noise, JPEG), and read by Tesseract 5.
Claims are REAL OCR outputs; the label is claim != typeset word.

usage: python gen_print.py <font_key> <n_words> [quick]
"""
import io
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.environ.get("RLG_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RAW_ROOT = os.environ.get("RLG_RAW_ROOT", os.path.join(ROOT, "raw"))
FONTS = {"sans": "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
         "serif": "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
         "mono": "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf"}


def vocabulary():
    words = set()
    for ds in ("IAM", "FUNSD", "CORD", "SROIE"):
        for l in open(f"{RAW_ROOT}/data/{ds}/manifest.jsonl"):
            for t in json.loads(l)["gt"].split():
                if t.isalpha() and t.isascii() and 2 <= len(t) <= 16:
                    words.add(t)
    return sorted(words)


def render(word, font_path, rng):
    font = ImageFont.truetype(font_path, 64)
    l, t, r, b = font.getbbox(word)
    img = Image.new("L", (r - l + 24, b - t + 24), 255)
    ImageDraw.Draw(img).text((12 - l, 12 - t), word, font=font, fill=int(rng.integers(0, 60)))
    # low-DPI scan: shrink so that the line is `h` px tall, blur, add noise, JPEG, upsample x2
    h = int(rng.integers(10, 15))
    w = max(4, round(img.width * h / img.height))
    img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.5, 2.0)))).resize((w, h), Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0.2, 0.6))))
    a = np.asarray(img, np.float32) + rng.normal(0, rng.uniform(4, 14), (h, w))
    img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO(); img.save(buf, "JPEG", quality=int(rng.integers(35, 80)))
    img = Image.open(io.BytesIO(buf.getvalue())).convert("L")
    return img.resize((w * 3, h * 3), Image.BICUBIC)


def work(args):
    import pytesseract
    i, word, fkey, split = args
    rng = np.random.default_rng(hash((i, fkey)) % (2 ** 32))
    img = render(word, FONTS[fkey], rng)
    path = f"{ROOT}/data/print/{fkey}/{split}_{i:05d}.png"
    img.convert("RGB").save(path)
    hyp = pytesseract.image_to_string(img, config="--psm 8").strip()
    return {"id": f"PRINT-{fkey}_{split}_{i:05d}", "split": split, "gt": word, "hyp": hyp, "path": path}


if __name__ == "__main__":
    fkey, n = sys.argv[1], int(sys.argv[2])
    os.makedirs(f"{ROOT}/data/print/{fkey}", exist_ok=True)
    V = vocabulary()
    rng = np.random.default_rng(0)
    # length-balanced sampling so that long words are well represented
    by_len = {}
    for w in V:
        by_len.setdefault(len(w), []).append(w)
    lens = [L for L in sorted(by_len) if 3 <= L <= 14]
    chosen = []
    while len(chosen) < 2 * n:
        L = lens[len(chosen) % len(lens)]
        chosen.append(by_len[L][rng.integers(len(by_len[L]))])
    perm = rng.permutation(len(chosen))
    # train and test vocabularies are disjoint
    uniq = sorted(set(chosen)); rng.shuffle(uniq); test_vocab = set(uniq[: len(uniq) // 2])
    tasks, cnt = [], {"train": 0, "test": 0}
    for j in perm:
        w = chosen[j]; sp = "test" if w in test_vocab else "train"
        if cnt[sp] < n:
            tasks.append((len(tasks), w, fkey, sp)); cnt[sp] += 1
    with Pool(48) as p:
        rows = p.map(work, tasks, chunksize=8)
    with open(f"{ROOT}/data/print/{fkey}/rows.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    ok = [r for r in rows if r["hyp"]]
    print(fkey, "n", len(rows), "nonempty", len(ok), "correct", np.mean([r["hyp"] == r["gt"] for r in ok]).round(3))
