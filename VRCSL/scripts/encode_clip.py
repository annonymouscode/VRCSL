"""Encode text, image, rationale and concept phrases with frozen CLIP ViT-B/32
and write the feature cache used by every training run.

  python scripts/encode_clip.py --posts data/crisismmd/posts.csv \
      --rationales data/crisismmd/rationales --out cache/crisismmd.pt

--rationales is a directory of *.jsonl files (from generate_rationales.py, or
your existing rationale files converted to the same fields: id, rationale,
tau, nu, damage_concepts, support_concepts).
"""
import argparse
import glob
import json
from pathlib import Path

import pandas as pd
import torch
from PIL import Image


def _feat(o):
    """transformers<5 returns a tensor, >=5 returns an output with pooler_output."""
    return o if torch.is_tensor(o) else o.pooler_output


@torch.no_grad()
def encode_texts(model, tok, texts, device, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        t = tok(texts[i:i + bs], padding=True, truncation=True, max_length=77,
                return_tensors="pt").to(device)
        out.append(_feat(model.get_text_features(**t)).float().cpu())
    return torch.cat(out) if out else torch.zeros(0, model.config.projection_dim)


@torch.no_grad()
def encode_images(model, proc, paths, device, bs=128):
    out = []
    for i in range(0, len(paths), bs):
        ims = []
        for p in paths[i:i + bs]:
            try:
                ims.append(Image.open(p).convert("RGB"))
            except Exception:
                print("unreadable image:", p)
                ims.append(Image.new("RGB", (224, 224)))
        px = proc(images=ims, return_tensors="pt")["pixel_values"].to(device)
        out.append(_feat(model.get_image_features(pixel_values=px)).float().cpu())
        if (i // bs) % 20 == 0:
            print(f"images {i + len(ims)}/{len(paths)}", flush=True)
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posts", required=True)
    ap.add_argument("--rationales", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    ap.add_argument("--classes", nargs="*", default=None,
                    help="fixed class order (default: sorted train labels)")
    ap.add_argument("--rationale_field", default="rationale", choices=["rationale", "raw"])
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    from transformers import CLIPModel, CLIPProcessor, CLIPTokenizer

    posts = pd.read_csv(a.posts)
    posts["id"] = posts["id"].astype(str)
    rat = {}
    for f in sorted(glob.glob(str(Path(a.rationales) / "*.jsonl"))):
        for line in open(f):
            if line.strip():
                r = json.loads(line)
                rat[str(r["id"])] = r
    missing = (~posts["id"].isin(rat)).sum()
    print(f"{len(posts)} posts, {len(rat)} rationales, {missing} posts without rationale")

    classes = a.classes or sorted(posts.loc[posts["split"] == "train", "label"].unique())
    cidx = {c: i for i, c in enumerate(classes)}
    print("classes:", classes)

    dev = a.device if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained(a.clip).to(dev).eval()
    tok = CLIPTokenizer.from_pretrained(a.clip)
    proc = CLIPProcessor.from_pretrained(a.clip)

    ids = posts["id"].tolist()
    texts = posts["text"].fillna("").astype(str).tolist()
    rtexts, tau, nu, concepts = [], [], [], []
    k_d = k_s = None
    for i in ids:
        r = rat.get(i, {})
        rtexts.append(str(r.get(a.rationale_field, "")))
        tau.append(int(r.get("tau", 0)))
        nu.append(int(r.get("nu", 0)))
        d = list(r.get("damage_concepts", ["", ""]))
        s = list(r.get("support_concepts", ["", ""]))
        k_d, k_s = k_d or len(d), k_s or len(s)
        d = (d + [""] * k_d)[:k_d]
        s = (s + [""] * k_s)[:k_s]
        concepts.append(d + s)
    K = k_d + k_s

    x_t = encode_texts(model, tok, texts, dev)
    x_r = encode_texts(model, tok, rtexts, dev)
    flat = [c for cs in concepts for c in cs]
    uniq = sorted({c for c in flat if c})
    emb = encode_texts(model, tok, uniq, dev)
    lut = {c: emb[j] for j, c in enumerate(uniq)}
    dim = x_t.shape[1]
    c = torch.zeros(len(ids), K, dim)
    c_empty = torch.ones(len(ids), K, dtype=torch.bool)
    for n, cs in enumerate(concepts):
        for k, phrase in enumerate(cs):
            if phrase:
                c[n, k] = lut[phrase]
                c_empty[n, k] = False
    x_v = encode_images(model, proc, posts["image_path"].tolist(), dev)

    split_map = {"train": 0, "val": 1, "test": 2, "conflict_test": 3}

    def lab(col):
        if col not in posts or posts[col].isna().all():
            return torch.full((len(ids),), -1, dtype=torch.long)
        return torch.tensor([cidx.get(v, -1) if isinstance(v, str) else -1 for v in posts[col]])

    cache = {
        "ids": ids, "x_t": x_t.half(), "x_v": x_v.half(), "x_r": x_r.half(), "c": c.half(),
        "c_empty": c_empty, "tau": torch.tensor(tau), "nu": torch.tensor(nu),
        "y": lab("label"), "split": torch.tensor([split_map[s] for s in posts["split"]]),
        "y_text": lab("text_label"), "y_image": lab("image_label"),
        "class_names": classes, "damage_idx": list(range(k_d)),
        "support_idx": list(range(k_d, K)), "clip": a.clip,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(cache, a.out)
    print(f"saved {a.out}: N={len(ids)} K={K} d={dim} | "
          f"nu=1 for {sum(nu)} posts | empty concept slots {c_empty.float().mean():.1%}")


if __name__ == "__main__":
    main()
