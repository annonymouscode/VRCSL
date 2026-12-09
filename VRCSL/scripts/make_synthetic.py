"""Synthetic feature cache for testing the pipeline without data/GPUs.
  python scripts/make_synthetic.py --out cache/synthetic.pt
"""
import argparse

import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cache/synthetic.pt")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    g = torch.Generator().manual_seed(a.seed)
    N, d, K, C = a.n, 512, 4, 4
    proto = torch.randn(C, d, generator=g)
    y = torch.randint(0, C, (N,), generator=g)
    noise = lambda: torch.randn(N, d, generator=g) * 3  # noqa: E731
    # conflicting posts: image shows another class
    conflict = torch.rand(N, generator=g) < 0.2
    y_img = torch.where(conflict, torch.randint(0, C, (N,), generator=g), y)
    x_t = proto[y] + noise()
    x_v = proto[y_img] + noise()
    x_r = proto[y] * 0.7 + noise()
    c = torch.randn(N, K, d, generator=g) + proto[y].unsqueeze(1) * 0.5
    c_empty = torch.rand(N, K, generator=g) < 0.2
    tau = torch.randint(-1, 2, (N,), generator=g)
    nu = (torch.rand(N, generator=g) < 0.9).long()
    split = torch.tensor([0] * int(.7 * N) + [1] * int(.1 * N) + [2] * (N - int(.7 * N) - int(.1 * N)))
    torch.save({"ids": [str(i) for i in range(N)], "x_t": x_t.half(), "x_v": x_v.half(),
                "x_r": x_r.half(), "c": c.half(), "c_empty": c_empty, "tau": tau, "nu": nu,
                "y": y, "split": split, "y_text": y, "y_image": y_img,
                "class_names": ["affected", "damage", "rescue", "not_humanitarian"],
                "damage_idx": [0, 1], "support_idx": [2, 3]}, a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
