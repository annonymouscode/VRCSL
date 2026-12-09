"""Offline VLM generation of modality-attribution rationales + concept phrases.

One process per GPU; each handles a shard of posts and appends to its own
JSONL file (resumable). Example on a 16-GPU DGX-2:

  for g in $(seq 0 15); do
    CUDA_VISIBLE_DEVICES=$g nohup python scripts/generate_rationales.py \
      --posts data/crisismmd/posts.csv --out data/crisismmd/rationales \
      --shard $g --num_shards 16 > logs/gen_$g.log 2>&1 &
  done

V100 GPUs (DGX-2 / DGX-1) do not support bfloat16 efficiently, so the default
dtype is float16. On A100/H100 use --dtype bfloat16.

Output, one JSON per line:
  id, raw, attribution (text|image|both|null), tau (+1|-1|0), nu (1|0),
  rationale, damage_concepts [2], support_concepts [2], gen_time_s, new_tokens
"""
import argparse
import json
import re
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

PROMPT_VERSION = "v2"
PROMPT = """You are analysing a social-media post shared during a natural disaster.
Post text: "{text}"
The image is attached.

Answer four questions about THIS post only.
1. attribution: which modality carries the humanitarian information?
   - "text" if the text contains it and the image adds little or nothing,
   - "image" if the image shows it and the text adds little or nothing,
   - "both" only if the text and the image EACH convey the same humanitarian information on their own.
2. rationale: one sentence justifying the choice, saying what the text states and what the image shows.
3. damage_concepts: up to 2 short phrases naming damage that is actually visible in the image or stated in the text. Write "none" if there is no damage.
4. support_concepts: up to 2 short phrases naming rescue, aid, donation or volunteering that is actually visible in the image or stated in the text. Write "none" if there is none.
Do not copy wording from these instructions and do not invent anything that is not in this post.

Answer ONLY with JSON:
{{"attribution": "...", "rationale": "...", "damage_concepts": ["...", "..."], "support_concepts": ["...", "..."]}}"""

EMPTY = {"", "none", "n/a", "na", "null", "nothing", "no", "-"}
TAU = {"text": 1, "text-led": 1, "image": -1, "image-led": -1, "visual": -1,
       "both": 0, "balanced": 0, "joint": 0, "jointly": 0}


def parse(raw, k_d=2, k_s=2):
    """Deterministic parsing rules (documented for the paper's supplementary)."""
    out = {"attribution": None, "tau": 0, "nu": 0, "rationale": raw.strip(),
           "damage_concepts": [""] * k_d, "support_concepts": [""] * k_s, "parse_ok": False}
    m = re.search(r"\{.*\}", raw, flags=re.S)
    obj = None
    if m:
        try:
            obj = json.loads(m.group(0))
        except json.JSONDecodeError:
            obj = None
    if obj is not None:
        out["parse_ok"] = True
        att = str(obj.get("attribution", "")).strip().lower()
        out["rationale"] = str(obj.get("rationale", "")).strip() or raw.strip()

        def concepts(key, k):
            vals = obj.get(key, [])
            if isinstance(vals, str):
                vals = [v for v in re.split(r"[;,]", vals)]
            vals = [str(v).strip().lower() for v in vals][:k]
            vals = ["" if v in EMPTY else v for v in vals]
            return vals + [""] * (k - len(vals))
        out["damage_concepts"] = concepts("damage_concepts", k_d)
        out["support_concepts"] = concepts("support_concepts", k_s)
    else:
        mm = re.search(r"attribution\W+(text|image|both|balanced|joint)", raw, flags=re.I)
        att = mm.group(1).lower() if mm else ""
    if att in TAU:
        out["attribution"] = att
        out["tau"] = TAU[att]
        out["nu"] = 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posts", required=True)
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--model", default="meta-llama/Llama-3.2-11B-Vision-Instruct")
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_new_tokens", type=int, default=160)
    ap.add_argument("--max_side", type=int, default=560, help="resize long image side")
    ap.add_argument("--limit", type=int, default=0, help="debug: only first N posts")
    a = ap.parse_args()

    from transformers import AutoModelForImageTextToText, AutoProcessor

    posts = pd.read_csv(a.posts)
    posts = posts.iloc[a.shard::a.num_shards]
    if a.limit:
        posts = posts.head(a.limit)
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"shard{a.shard:02d}.jsonl"
    done = set()
    if out_file.exists():
        done = {json.loads(l)["id"] for l in open(out_file) if l.strip()}
    posts = posts[~posts["id"].astype(str).isin(done)]
    print(f"shard {a.shard}: {len(posts)} posts to generate ({len(done)} already done)")

    dtype = getattr(torch, a.dtype)
    processor = AutoProcessor.from_pretrained(a.model)
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(a.model, torch_dtype=dtype,
                                                        device_map="cuda").eval()
    meta = {"model": a.model, "dtype": a.dtype, "max_new_tokens": a.max_new_tokens,
            "decoding": "greedy", "prompt_version": PROMPT_VERSION, "prompt": PROMPT, "max_side": a.max_side}
    (out_dir / "generation_config.json").write_text(json.dumps(meta, indent=1))

    def load_img(p):
        try:
            im = Image.open(p).convert("RGB")
        except Exception:
            im = Image.new("RGB", (224, 224))
        im.thumbnail((a.max_side, a.max_side))
        return im

    rows = posts.to_dict("records")
    with open(out_file, "a") as f:
        for i in range(0, len(rows), a.batch_size):
            batch = rows[i:i + a.batch_size]
            texts, images = [], []
            for r in batch:
                msg = [{"role": "user", "content": [
                    {"type": "image"},
                    {"type": "text", "text": PROMPT.format(text=str(r["text"])[:1000])}]}]
                texts.append(processor.apply_chat_template(msg, add_generation_prompt=True))
                images.append([load_img(r["image_path"])])
            inputs = processor(images=images, text=texts, add_special_tokens=False,
                               padding=True, return_tensors="pt").to(model.device)
            torch.cuda.synchronize()
            t0 = time.time()
            with torch.no_grad():
                gen = model.generate(**inputs, max_new_tokens=a.max_new_tokens, do_sample=False)
            torch.cuda.synchronize()
            dt = (time.time() - t0) / len(batch)
            new = gen[:, inputs["input_ids"].shape[1]:]
            for r, ids in zip(batch, new):
                raw = processor.decode(ids, skip_special_tokens=True)
                rec = {"id": str(r["id"]), "raw": raw, **parse(raw), "gen_time_s": dt,
                       "new_tokens": int((ids != processor.tokenizer.pad_token_id).sum())}
                f.write(json.dumps(rec) + "\n")
            f.flush()
            if (i // a.batch_size) % 20 == 0:
                print(f"shard {a.shard}: {i + len(batch)}/{len(rows)}  {dt:.2f}s/post", flush=True)


if __name__ == "__main__":
    main()
