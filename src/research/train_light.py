"""Train a lighter webcam model on the same group-split manifest.

  python -m src.research.train_light manifest_resolved.csv --arch r2plus1d_18 --size 112 --frames 16
  python -m src.research.train_light manifest_resolved.csv --arch x3d_m
  python -m src.research.train_light manifest_resolved.csv --arch movinet_a0
  python -m src.research.train_light manifest_resolved.csv --arch tsm_mobilenet_v2

Manifest: path,label,split (train/val/test),group_id[,source], as written by
the training notebook or src.research.group_split; paths relative to the
manifest folder or --root. Run on a GPU (Kaggle T4); CPU works only for a
smoke test (--limit).

Input matches the app: frames shrunk to 480 px, T consecutive frames, short
side resized to size + 32 and centre-cropped at evaluation (random crop,
flip and colour jitter when training). The checkpoint picks the epoch with
the best validation macro-F1 and the threshold that maximises it, and stores
chosen_config, the manifest SHA-256 and the git commit, so src.infer loads
it and the run can be traced. The test split is scored once at the end
(centre clip per video) into metrics.json and test_predictions.csv, the
format src.research.aggregate reads; run src.research.eval_checkpoints for
the app's full window pipeline next to the deployed checkpoints.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, ClipTransform
from src.models.light import DEFAULTS, X3D_NORM, build
from src.research.provenance import describe
from src.research.temporal_rules import macro_f1
from src.utils.config import project_root


def read_clip(path: str, frames: int, train: bool, max_side: int = 480) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    start = random.randint(0, max(0, n - frames)) if train else max(0, (n - frames) // 2)
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    out = []
    while len(out) < frames:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        if max(h, w) > max_side:
            s = max_side / max(h, w)
            bgr = cv2.resize(bgr, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not out:
        raise RuntimeError(f"cannot decode {path}")
    if len(out) < frames:  # short clip: repeat frames like src.data.preprocess.sample_indices
        out = [out[i] for i in np.linspace(0, len(out) - 1, frames).astype(int)]
    return out


class ClipSet(Dataset):
    def __init__(self, rows: pd.DataFrame, frames: int, size: int, train: bool, norm):
        self.rows, self.frames, self.train = rows.reset_index(drop=True), frames, train
        self.transform = ClipTransform(size, train=train, mean=norm[0], std=norm[1])

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows.iloc[i]
        return self.transform(read_clip(r.resolved, self.frames, self.train)), int(r.label)


@torch.no_grad()
def predict(model, loader, device) -> np.ndarray:
    model.eval()
    probs = []
    for x, _ in loader:
        with torch.autocast(device.type, enabled=device.type == "cuda"):
            logits, _ = model(x.to(device, non_blocking=True))
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
    return np.concatenate(probs)


def best_threshold(y: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    taus = np.round(np.arange(0.05, 0.951, 0.05), 2)
    scores = [macro_f1(y, (p >= t).astype(int)) for t in taus]
    i = int(np.argmax(scores))
    return float(taus[i]), float(scores[i])


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Huấn luyện mô hình nhẹ cho luồng webcam")
    ap.add_argument("manifest")
    ap.add_argument("--arch", required=True, choices=sorted(DEFAULTS))
    ap.add_argument("--frames", type=int, default=None)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--root", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=None, help="chỉ dùng N video mỗi tập (thử nhanh)")
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--out", default="checkpoints")
    args = ap.parse_args()

    frames = args.frames or DEFAULTS[args.arch][0]
    size = args.size or DEFAULTS[args.arch][1]
    if args.arch == "x3d_m" and (frames, size) != (16, 224):
        raise SystemExit("x3d_m chỉ chạy ở 16 khung, 224 px (lớp pooling của head cố định)")
    name = f"{args.arch}_{size}px_{frames}f_s{args.seed}"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    manifest = Path(args.manifest)
    m = pd.read_csv(manifest, dtype=str)
    m["label"] = m.label.astype(int)
    base = Path(args.root) if args.root else manifest.parent
    m["resolved"] = [str(p if Path(p).is_absolute() else base / p) for p in m.path]
    if "resolved_path" in m.columns:  # notebook manifests already hold the Kaggle path
        m["resolved"] = m.resolved_path.fillna(m.resolved)
    splits = {s: m[m.split == s] for s in ("train", "val", "test")}
    if splits["train"].empty or splits["val"].empty:
        raise SystemExit("Manifest cần có split train và val")
    if args.limit:
        splits = {s: d.groupby("label").head(args.limit // 2 or 1) for s, d in splits.items()}
    leak = set(splits["train"].get("group_id", [])) & (set(splits["val"].get("group_id", []))
                                                       | set(splits["test"].get("group_id", [])))
    if leak:
        raise SystemExit(f"Rò rỉ: {len(leak)} group_id nằm ở cả train và val/test")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    norm = X3D_NORM if args.arch == "x3d_m" else (IMAGENET_MEAN, IMAGENET_STD)
    loaders = {s: DataLoader(ClipSet(d, frames, size, s == "train", norm), batch_size=args.batch,
                             shuffle=s == "train", num_workers=args.workers, pin_memory=device.type == "cuda",
                             drop_last=s == "train" and len(d) > args.batch)
               for s, d in splits.items() if len(d)}
    model = build(args.arch, pretrained=not args.no_pretrained, frames=frames).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps = args.epochs * len(loaders["train"])
    warmup = len(loaders["train"])
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / max(1, steps - warmup))))
    scaler = torch.amp.GradScaler(enabled=device.type == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    print(f"{name}: train {len(splits['train'])}, val {len(splits['val'])}, test {len(splits['test'])}, {device}")

    out_dir = Path(args.out) if Path(args.out).is_absolute() else project_root() / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / f"{name}.pt"
    y_val = splits["val"].label.to_numpy()
    best, history, stale = -1.0, [], 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        started, total = time.time(), 0.0
        for x, y in loaders["train"]:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device.type, enabled=device.type == "cuda"):
                logits, _ = model(x)
                loss = loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            total += loss.item() * len(y)
        p_val = predict(model, loaders["val"], device)
        tau, f1 = best_threshold(y_val, p_val)
        history.append({"epoch": epoch, "train_loss": total / len(splits["train"]), "val_f1_macro": f1,
                        "val_threshold": tau, "seconds": round(time.time() - started)})
        print(f"epoch {epoch}: loss {history[-1]['train_loss']:.4f}, val macro-F1 {f1:.4f} @ {tau}")
        if f1 > best:
            best, stale = f1, 0
            torch.save({
                "model": model.state_dict(),
                "chosen_config": {"name": name, "model": args.arch, "frames": frames, "size": size,
                                  "threshold": tau, "source": "src/research/train_light.py"},
                "val": {"f1_macro": f1, "threshold": tau, "n": len(y_val), "epoch": epoch},
                "args": vars(args), "history": history,
                "provenance": describe([], manifest, train_groups=int(splits["train"].get("group_id", splits["train"].path).nunique())),
            }, ckpt_path)
        else:
            stale += 1
            if stale >= args.patience:
                print(f"dừng sớm sau {args.patience} epoch không cải thiện")
                break

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    tau = ckpt["chosen_config"]["threshold"]
    result = {"experiment": name, "seed": args.seed, "init_from": "pretrained" if not args.no_pretrained else "scratch",
              "best_epoch": ckpt["val"]["epoch"], "val": ckpt["val"], "history": history,
              "params_million": round(sum(p.numel() for p in model.parameters()) / 1e6, 2)}
    if "test" in loaders:
        t = splits["test"]
        p = predict(model, loaders["test"], device)
        y, pred = t.label.to_numpy(), (p >= tau).astype(int)
        result["test"] = {"threshold": tau, "n": len(y), "accuracy": float((y == pred).mean()),
                          "f1_macro": macro_f1(y, pred)}
        pd.DataFrame({"path": t.path.to_numpy(), "label": y, "prob": p, "pred": pred,
                      "group_id": t.get("group_id", t.path).to_numpy(),
                      "source": t.get("source", pd.Series([""] * len(t))).to_numpy()}).to_csv(
            out_dir / f"{name}_test_predictions.csv", index=False)
        print(f"test (clip giữa video): acc {result['test']['accuracy']:.4f}, macro-F1 {result['test']['f1_macro']:.4f}")
    run_dir = out_dir / name
    run_dir.mkdir(exist_ok=True)
    (run_dir / "metrics.json").write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    if (out_dir / f"{name}_test_predictions.csv").exists():
        (out_dir / f"{name}_test_predictions.csv").replace(run_dir / "test_predictions.csv")
    print(f"saved: {ckpt_path}, {run_dir}")


if __name__ == "__main__":
    main()
