"""Efficiency at two boundaries (rebuttal C1).

  (i)  head-only     : trainable params + GFLOPs of the VRCSL head per post
  (ii) end-to-end    : + frozen CLIP ViT-B/32 (image, text, rationale, K concepts)
                       + VLM rationale/concept generation (measured time per
                         post from the generation logs, and an analytic FLOP
                         estimate 2 * params * tokens)

  python scripts/efficiency.py --features cache/crisismmd.pt \
      --rationales data/crisismmd/rationales --presets A0_backbone A1_rationale A5_full
"""
import argparse
import glob
import json
import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from vrcsl.model import VRCSL, ModelConfig, count_trainable  # noqa: E402
from vrcsl.presets import PRESETS  # noqa: E402


def flops(fn):
    with FlopCounterMode(display=False) as fc:
        fn()
    return fc.get_total_flops()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="")
    ap.add_argument("--rationales", default="")
    ap.add_argument("--presets", nargs="+", default=["A0_backbone", "A1_rationale", "A5_full"])
    ap.add_argument("--clip", default="openai/clip-vit-base-patch32")
    ap.add_argument("--vlm_params_b", type=float, default=10.6, help="VLM params (billions)")
    ap.add_argument("--vlm_prompt_tokens", type=int, default=0,
                    help="prompt length incl. image tokens; 0 = skip FLOP estimate")
    ap.add_argument("--num_classes", type=int, default=4)
    ap.add_argument("--K", type=int, default=4)
    ap.add_argument("--text_tokens", type=int, default=77)
    ap.add_argument("--out", default="tables/efficiency.json")
    a = ap.parse_args()

    res = {"head": {}, "per_post": {}}
    d, K = 512, a.K
    x = lambda *s: torch.randn(*s)  # noqa: E731
    for p in a.presets:
        mo, _ = PRESETS[p]
        cfg = ModelConfig(num_classes=a.num_classes, **mo)
        m = VRCSL(cfg).eval()
        inp = (x(1, d), x(1, d), x(1, d), x(1, K, d), torch.zeros(1, K, dtype=torch.bool),
               torch.rand(1, 11))
        f = flops(lambda: m(*inp))
        res["head"][p] = {"trainable_M": count_trainable(m) / 1e6, "GFLOPs": f / 1e9}
        print(f"head {p:20s} params {count_trainable(m)/1e6:6.3f}M  GFLOPs {f/1e9:.5f}")

    try:
        from transformers import CLIPModel
        clip = CLIPModel.from_pretrained(a.clip).eval()
        with torch.no_grad():
            fi = flops(lambda: clip.get_image_features(pixel_values=x(1, 3, clip.config.vision_config.image_size, clip.config.vision_config.image_size)))
            ids = torch.randint(0, clip.config.text_config.vocab_size, (1, a.text_tokens))
            ft = flops(lambda: clip.get_text_features(input_ids=ids))
        n_text = 2 + K  # post text + rationale + K concepts
        res["clip"] = {"image_GFLOPs": fi / 1e9, "text_GFLOPs_per_string": ft / 1e9,
                       "strings_per_post": n_text,
                       "total_GFLOPs_per_post": (fi + n_text * ft) / 1e9,
                       "params_M": sum(p.numel() for p in clip.parameters()) / 1e6,
                       "note": f"text at {a.text_tokens} tokens (upper bound; concepts are short)"}
        print(f"CLIP per post: image {fi/1e9:.2f} + {n_text} x text {ft/1e9:.2f} "
              f"= {(fi + n_text*ft)/1e9:.2f} GFLOPs")
    except Exception as e:  # no network / model
        print("CLIP FLOPs skipped:", e)

    if a.rationales:
        times, toks = [], []
        for f in glob.glob(str(Path(a.rationales) / "*.jsonl")):
            for line in open(f):
                r = json.loads(line)
                if "gen_time_s" in r:
                    times.append(r["gen_time_s"])
                    toks.append(r.get("new_tokens", 0))
        if times:
            t = torch.tensor(times)
            nt = sum(toks) / len(toks)
            v = {"posts": len(times), "sec_per_post_mean": float(t.mean()),
                 "sec_per_post_median": float(t.median()), "new_tokens_mean": nt}
            if a.vlm_prompt_tokens:
                v["approx_TFLOPs_per_post"] = 2 * a.vlm_params_b * 1e9 * (
                    a.vlm_prompt_tokens + nt) / 1e12
            res["vlm"] = v
            print("VLM generation:", v)

    if "clip" in res:
        for p, h in res["head"].items():
            res["per_post"][p] = {"head_GFLOPs": h["GFLOPs"],
                                  "head+clip_GFLOPs": h["GFLOPs"] + res["clip"]["total_GFLOPs_per_post"]}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print("saved", a.out)


if __name__ == "__main__":
    main()
