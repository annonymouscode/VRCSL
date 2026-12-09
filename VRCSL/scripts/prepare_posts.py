"""Build a unified posts.csv for any dataset.

Output columns: id, text, image_path, label, split, text_label, image_label
  (text_label / image_label may be empty; they enable the conflict-subset study)

CrisisMMD (v2.0) -----------------------------------------------------------
  python scripts/prepare_posts.py inspect      # check columns / agreed vs all first
  python scripts/prepare_posts.py crisismmd \
      --tsv_dir /path/to/CrisisMMD_v2.0/crisismmd_datasplit_all --image_root /path/to/CrisisMMD_v2.0/data_image \
      --label_map configs/label_map_crisismmd.json --out data/crisismmd/posts.csv

  IMPORTANT: the *agreed-label* split (crisismmd_datasplit_agreed_label) only
  keeps posts whose text and image labels AGREE, so it has no conflicting posts.
  For the conflict-subset experiment use the `_all` split (or the raw
  annotations), which keeps label_text and label_image separately. If the paper
  was trained on the agreed-label split, train on that one and use the `_all`
  test posts that are NOT in it as the conflict evaluation set
  (--conflict_tsv_dir).

Generic CSV (e.g. TSEqD) ------------------------------------------------------
  python scripts/prepare_posts.py generic --csv tseqd.csv --text_col text \
      --image_col image --label_col label --split_col split --image_root /data/tseqd \
      --out data/tseqd/posts.csv
"""
import argparse
import json
from pathlib import Path

import pandas as pd


def map_labels(series, mapping):
    return series.map(lambda x: mapping.get(str(x).strip(), None) if pd.notna(x) else None)


def resolve_image(p, image_root):
    """CrisisMMD stores paths like 'data_image/hurricane_harvey/10_9_2017/xxx.jpg'.
    `image_root` points at the data_image folder itself."""
    v = str(p).strip()
    if v.startswith("data_image/"):
        v = v[len("data_image/"):]
    return str(Path(image_root) / v)


def read_crisismmd(tsv_dir, task, fname):
    f = Path(tsv_dir) / f"task_{task}_text_img_{fname}.tsv"
    return pd.read_csv(f, sep="\t", quoting=3, dtype=str)  # quoting=3: tweets contain quotes


def crisismmd_frame(df, split, mapping, a):
    lt = df["label_text"] if "label_text" in df else None
    li = df["label_image"] if "label_image" in df else None
    return pd.DataFrame({
        "id": df["tweet_id"].astype(str) + "_" + df["image_id"].astype(str),
        "text": df["tweet_text"],
        "image_path": df["image"].map(lambda p: resolve_image(p, a.image_root)),
        "label": map_labels(df[a.label_col], mapping),
        "split": split,
        "text_label": map_labels(lt, mapping) if lt is not None else None,
        "image_label": map_labels(li, mapping) if li is not None else None,
    })


def crisismmd(a):
    mapping = {k: v for k, v in json.load(open(a.label_map)).items() if not k.startswith("_")}
    frames = []
    for split, fname in (("train", "train"), ("val", "dev"), ("test", "test")):
        df = read_crisismmd(a.tsv_dir, a.task, fname)
        if a.agreed_only:
            # agreed-label setting (Abavisani et al. 2020 and most baselines):
            # keep posts whose text and image labels agree; conflicting TEST posts
            # are kept separately as split "conflict_test" for the C3 analysis
            agree = df["label_text_image"].str.strip() == "Positive"
            if split == "test":
                frames.append(crisismmd_frame(df[~agree], "conflict_test", mapping, a))
            df = df[agree]
        frames.append(crisismmd_frame(df, split, mapping, a))
    out = pd.concat(frames, ignore_index=True)
    if a.conflict_tsv_dir:
        # train/val/test from the agreed split; extra conflicting test posts from the _all split
        extra = crisismmd_frame(read_crisismmd(a.conflict_tsv_dir, a.task, "test"),
                                "conflict_test", mapping, a)
        extra = extra[~extra["id"].isin(set(out["id"]))]
        out = pd.concat([out, extra], ignore_index=True)
    return out


def inspect(a):
    """Print what is inside the CrisisMMD TSVs (columns, sizes, agreement)."""
    for fname in ("train", "dev", "test"):
        df = read_crisismmd(a.tsv_dir, a.task, fname)
        print(f"\n== task_{a.task}_text_img_{fname}.tsv: {len(df)} rows")
        print("columns:", list(df.columns))
        for c in ("label", "label_text", "label_image", "label_text_image"):
            if c in df:
                print(f"  {c}: {df[c].value_counts().to_dict()}")
        if "label_text" in df and "label_image" in df:
            dis = (df["label_text"] != df["label_image"]).sum()
            print(f"  rows with label_text != label_image: {dis}  "
                  f"({'AGREED-label split: no conflicting posts' if dis == 0 else 'contains conflicting posts'})")
            if dis and "label" in df:
                d = df[df["label_text"] != df["label_image"]]
                print(f"  on those rows, label == label_text: {(d['label'] == d['label_text']).mean():.2f}, "
                      f"label == label_image: {(d['label'] == d['label_image']).mean():.2f}")
        ex = df["image"].iloc[0]
        rp = resolve_image(ex, a.image_root)
        print(f"  example image: {ex} -> {rp}  exists={Path(rp).exists()}")


def generic(a):
    df = pd.read_csv(a.csv, sep=a.sep)
    mapping = ({k: v for k, v in json.load(open(a.label_map)).items() if not k.startswith("_")}
               if a.label_map else None)
    lab = df[a.label_col].astype(str)
    out = pd.DataFrame({
        "id": df[a.id_col].astype(str) if a.id_col else df.index.astype(str),
        "text": df[a.text_col],
        "image_path": df[a.image_col].map(lambda p: str(Path(a.image_root) / str(p))),
        "label": map_labels(lab, mapping) if mapping else lab,
        "split": df[a.split_col].map(lambda s: {"dev": "val", "valid": "val",
                                                "validation": "val"}.get(str(s), str(s))),
    })
    for c, name in ((a.text_label_col, "text_label"), (a.image_label_col, "image_label")):
        out[name] = (map_labels(df[c].astype(str), mapping) if mapping else df[c]) if c else None
    return out


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="kind", required=True)
    for name in ("crisismmd", "inspect"):
        c = sub.add_parser(name)
        c.add_argument("--tsv_dir", required=True, help="folder with task_<task>_text_img_{train,dev,test}.tsv")
        c.add_argument("--image_root", required=True, help="the data_image folder of CrisisMMD")
        c.add_argument("--task", default="humanitarian")
        if name == "crisismmd":
            c.add_argument("--label_col", default="label")
            c.add_argument("--label_map", default="configs/label_map_crisismmd.json")
            c.add_argument("--agreed_only", action="store_true",
                           help="train/val/test on label_text_image==Positive; disagreeing "
                                "test posts become split conflict_test")
            c.add_argument("--conflict_tsv_dir", default="",
                           help="folder with the non-agreed (_all) TSVs, if --tsv_dir is agreed-label")
            c.add_argument("--out", required=True)
    g = sub.add_parser("generic")
    g.add_argument("--csv", required=True)
    g.add_argument("--sep", default=",")
    g.add_argument("--id_col", default="")
    g.add_argument("--text_col", default="text")
    g.add_argument("--image_col", default="image")
    g.add_argument("--image_root", default="")
    g.add_argument("--label_col", default="label")
    g.add_argument("--split_col", default="split")
    g.add_argument("--text_label_col", default="")
    g.add_argument("--image_label_col", default="")
    g.add_argument("--label_map", default="")
    g.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.kind == "inspect":
        inspect(a)
        return
    out = crisismmd(a) if a.kind == "crisismmd" else generic(a)
    before = len(out)
    out = out[out["label"].notna()].reset_index(drop=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    print(f"wrote {len(out)} posts ({before - len(out)} dropped by label map) -> {a.out}")
    print(out.groupby(["split", "label"]).size().unstack(fill_value=0))
    if out["text_label"].notna().any():
        has = out["text_label"].notna() & out["image_label"].notna()
        conf = has & (out["text_label"] != out["image_label"])
        print(f"posts with both modality labels: {has.sum()}, conflicting: {conf.sum()}")
        print(out[conf].groupby("split").size())


if __name__ == "__main__":
    main()
