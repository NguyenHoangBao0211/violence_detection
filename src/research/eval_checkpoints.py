"""Run several checkpoints on one test manifest and keep every prediction.

Replaces the one-off Kaggle evaluation script: the test list, the code
version and the checkpoint hashes are saved next to the predictions, so the
paper's test tables can be rebuilt from this folder alone.

Manifest: CSV with path,label and optionally split, group_id, source,
session_id, persons, location (src.research.group_split writes one; the
training notebook's manifest_resolved.csv works too). Paths are relative to
the manifest's folder unless --root is given.

Windows follow the upload page (src.infer): window length and threshold come
from each checkpoint. --stride 8 (default) scores every window, which
temporal_rules needs on long videos; --stride app widens the stride to about
32 windows per video, exactly like the upload page.

  python -m src.research.eval_checkpoints data/field/split.csv \
      --checkpoint checkpoints/base_best.pt checkpoints/final_best.pt --split test

Writes to --out (default reports/research/eval_<manifest name>):
  window_predictions.csv  checkpoint,path,window,start_s,end_s,prob
  video_predictions.csv   one row per checkpoint and video (+ all manifest columns)
  run_info.json           git commit, checkpoint/manifest SHA-256, device, settings
  metrics.json, report.md video-level metrics (majority rule), Wilson and
                          group-bootstrap CIs, per source/location, McNemar
A rerun skips videos already in window_predictions.csv for that checkpoint.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from src.infer import _video_fps, app_stride, count_frames, iter_window_probs, load_detector
from src.research.provenance import describe
from src.research.stats import bootstrap, ci, mcnemar, wilson
from src.research.temporal_rules import macro_f1, video_label
from src.utils.config import load_config, project_root

BREAKDOWN = ("source", "location", "session_id")


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    tp, tn = int(((pred == 1) & (y == 1)).sum()), int(((pred == 0) & (y == 0)).sum())
    fp, fn = int(((pred == 1) & (y == 0)).sum()), int(((pred == 0) & (y == 1)).sum())
    n = len(y)
    out = {"n": n, "tp": tp, "tn": tn, "fp": fp, "fn": fn}
    for name, k, m in (("accuracy", tp + tn, n), ("recall", tp, tp + fn), ("specificity", tn, tn + fp),
                       ("precision", tp, tp + fp)):
        out[name] = k / m if m else float("nan")
        out[f"{name}_ci"] = wilson(k, m)
    out["f1"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else float("nan")
    out["f1_macro"] = macro_f1(y, pred)
    return out


def score_videos(manifest: pd.DataFrame, ckpt: Path, stride_arg: str, batch: int,
                 done: set[str], win_csv: Path) -> None:
    model, cfg, device = load_detector(ckpt, load_config(project_root() / "configs/default.yaml"))
    window = int(cfg["infer"].get("window_frames", cfg["data"]["num_frames"]))
    base = max(1, int(cfg["infer"].get("stride", max(1, window // 2))))
    todo = manifest[~manifest.path.isin(done)]
    print(f"== {ckpt.name}: {len(todo)} video cần chấm (cửa sổ {window} khung)")
    for i, r in enumerate(todo.itertuples(), 1):
        started = time.perf_counter()
        fps = _video_fps(r.resolved)
        stride = app_stride(count_frames(r.resolved), window, base) if stride_arg == "app" else int(stride_arg)
        rows = [{"checkpoint": str(ckpt), "path": r.path, "window": j, "start_s": round(s / fps, 3),
                 "end_s": round(e / fps, 3), "prob": round(p, 6)}
                for j, (s, e, p) in enumerate(iter_window_probs(model, cfg, device, r.resolved, stride, batch))]
        pd.DataFrame(rows).to_csv(win_csv, mode="a", header=not win_csv.exists(), index=False)
        print(f"  [{i}/{len(todo)}] {Path(r.path).name}: {len(rows)} cửa sổ, {time.perf_counter() - started:.1f}s")
    return cfg


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chạy nhiều checkpoint trên cùng tập test và lưu dự đoán từng mẫu")
    ap.add_argument("manifest")
    ap.add_argument("--checkpoint", nargs="+", required=True)
    ap.add_argument("--split", default="test", help="giá trị cột split cần chấm; 'all' = mọi dòng")
    ap.add_argument("--root", default=None, help="thư mục gốc cho đường dẫn tương đối")
    ap.add_argument("--stride", default="8", help="bước trượt (khung) hoặc 'app' như trang tải lên")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    manifest_path = Path(args.manifest)
    m = pd.read_csv(manifest_path, dtype=str)
    m["label"] = m.label.astype(int)
    if args.split != "all":
        if "split" not in m.columns:
            raise SystemExit("Manifest không có cột split; dùng --split all")
        m = m[m.split == args.split].copy()
    if m.empty:
        raise SystemExit(f"Không có dòng nào với split={args.split}")
    base = Path(args.root) if args.root else manifest_path.parent
    m["resolved"] = [str(p if Path(p).is_absolute() else base / p) for p in m.path]
    gone = [p for p in m.resolved if not Path(p).is_file()]
    if gone:
        raise SystemExit(f"{len(gone)} video không tồn tại, ví dụ {gone[:3]}")
    if "group_id" not in m.columns:
        m["group_id"] = m.get("session_id", m.path)

    root = project_root()
    ckpts = [Path(c) if Path(c).exists() else root / c for c in args.checkpoint]
    out = Path(args.out) if args.out else root / "reports/research" / f"eval_{manifest_path.stem}"
    out.mkdir(parents=True, exist_ok=True)
    win_csv = out / "window_predictions.csv"
    info = describe(ckpts, manifest_path, split=args.split, stride=args.stride, n_videos=len(m))
    (out / "run_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")

    thresholds = {}
    for ckpt in ckpts:
        done = set()
        if win_csv.exists():
            prev = pd.read_csv(win_csv, usecols=["checkpoint", "path"])
            done = set(prev[prev.checkpoint == str(ckpt)].path)
        cfg = score_videos(m, ckpt, args.stride, args.batch, done, win_csv)
        thresholds[str(ckpt)] = float(cfg["infer"].get("threshold", 0.5))

    win = pd.read_csv(win_csv)
    rows = []
    for ckpt in map(str, ckpts):
        w = win[win.checkpoint == ckpt]
        thr = thresholds[ckpt]
        for r in m.itertuples():
            p = w[w.path == r.path].sort_values("window").prob.to_numpy()
            if not len(p):
                continue
            rec = {c: getattr(r, c) for c in m.columns if c != "resolved"}
            rec.update(checkpoint=ckpt, threshold=thr, n_windows=len(p), prob_mean=float(p.mean()),
                       prob_max=float(p.max()), frac_violent=float((p >= thr).mean()),
                       duration_s=float(w[w.path == r.path].end_s.max()),
                       pred=video_label("majority", p, thr))
            rows.append(rec)
    vids = pd.DataFrame(rows)
    vids.to_csv(out / "video_predictions.csv", index=False)

    metrics, lines = {}, [f"# Đánh giá trên {manifest_path.name} (split={args.split})", "",
                          f"Commit {info['git']['commit'] or '?'}{' (có thay đổi chưa commit)' if info['git']['dirty'] else ''}; "
                          f"manifest SHA-256 {info['manifest']['sha256'][:12]}; luật đa số như trang tải lên.", "",
                          "| Checkpoint | n | Acc. [KTC] | Prec. | Rec. [KTC] | Spec. [KTC] | F1 [KTC bootstrap] |",
                          "| --- | --- | --- | --- | --- | --- | --- |"]
    preds = {}
    for ckpt in map(str, ckpts):
        v = vids[vids.checkpoint == ckpt].set_index("path").loc[m.path]
        y, pred = v.label.to_numpy(int), v.pred.to_numpy(int)
        preds[ckpt] = pred
        res = binary_metrics(y, pred)
        f1 = lambda idx: binary_metrics(y[idx], pred[idx])["f1"]
        res["f1_ci"] = ci(bootstrap(f1, v.group_id.astype(str).to_numpy(), args.n_boot))
        res["by"] = {}
        for col in BREAKDOWN:
            if col in v.columns and v[col].nunique() > 1:
                res["by"][col] = {str(k): binary_metrics(g.label.to_numpy(int), g.pred.to_numpy(int))
                                  for k, g in v.groupby(col)}
        metrics[ckpt] = res
        c = lambda k: f"{res[k]:.3f} [{res[k + '_ci'][0]:.3f}; {res[k + '_ci'][1]:.3f}]"
        lines.append(f"| {Path(ckpt).name} | {res['n']} | {c('accuracy')} | {res['precision']:.3f} | {c('recall')} "
                     f"| {c('specificity')} | {c('f1')} |")
    y = m.label.to_numpy(int)
    if len(ckpts) > 1:
        lines += ["", "McNemar chính xác (video chỉ một mô hình đúng):", ""]
        metrics["_mcnemar"] = {}
        for a, b in combinations(map(str, ckpts), 2):
            t = mcnemar(y, preds[a], preds[b])
            metrics["_mcnemar"][f"{Path(a).name} vs {Path(b).name}"] = t
            lines.append(f"- {Path(a).name} vs {Path(b).name}: {t['only_a_right']} so với {t['only_b_right']}, "
                         f"p = {t['p_value']:.4g}")
    for ckpt in map(str, ckpts):
        for col, groups in metrics[ckpt]["by"].items():
            lines += ["", f"{Path(ckpt).name} theo {col}:", "",
                      "| " + col + " | n | Acc. | Rec. | Spec. |", "| --- | --- | --- | --- | --- |"]
            lines += [f"| {k} | {g['n']} | {g['accuracy']:.3f} | {g['recall']:.3f} | {g['specificity']:.3f} |"
                      for k, g in groups.items()]
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False, default=float), encoding="utf-8")
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
