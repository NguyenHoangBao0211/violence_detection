"""False alarms per hour on webcam footage with no violence (RQ: how often
does the camera raise a false alert?).

Two ways to measure, both on 1-2 hours of ordinary activity in front of the
camera (walking, sitting, waving, several people, lights on/off):

replay  Score a recording offline with the Camera page's exact pipeline:
        frames shrunk to 640 px and JPEG 0.9, one request every 8 frames with
        the newest window, YOLO person crop and the motion gate
        (run_inference_frames), the MoViNet veto when enabled, and the
        browser's event state machine (2 hits to start, 2 misses below
        threshold - 0.15 to end, 60 s cap). Every window score is saved, so
        --from-csv re-runs the state machine without the model. Offline the
        server never falls behind, so every window is scored; the live page
        skips windows on a slow CPU, which can only lower its alarm count.

  python record_webcam.py --output data/calm/calm_01.mp4 --seconds 3600 --fps 30
  python -m src.research.false_alarms replay data/calm/*.mp4

history Run the Camera page itself for the session and count the webcam
        events it saved between two clock times.

  python -m src.research.false_alarms history --start 2026-12-06T09:00 --end 2026-12-06T11:00

The rate comes with an exact Poisson 95% CI. Zero alarms in T hours only
shows the rate is below about 3/T per hour.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.research.stats import poisson_rate_ci
from src.utils.config import project_root

# web/templates/live.html
START_AFTER_VIOLENCE = 2
END_AFTER_NONVIOLENCE = 2
EXIT_MARGIN = 0.15
MAX_EVENT_S = 60.0
MOVINET_VETO, MOVINET_MEMORY, MOVINET_CAP = 0.1, 3, 0.3
MAX_SEND_SIDE, JPEG_QUALITY, HOP = 640, 90, 8


def browser_events(windows: pd.DataFrame) -> list[dict]:
    """live.html updateEvent(): windows with prob, threshold, win_start, win_end, mark, movinet."""
    events, candidate, active, exit_streak, movinet_hist = [], None, None, 0, []
    for w in windows.itertuples():
        p = float(w.prob)
        if pd.notna(getattr(w, "movinet", np.nan)):
            movinet_hist = (movinet_hist + [float(w.movinet)])[-MOVINET_MEMORY:]
            if max(movinet_hist) < MOVINET_VETO and MOVINET_CAP < p < 0.8:
                p = MOVINET_CAP
        thr, mark = float(w.threshold), float(w.mark)
        if active is None:
            if p >= thr:
                candidate = ({"start": min(candidate["start"], mark), "hits": candidate["hits"] + 1,
                              "peak": max(candidate["peak"], p)} if candidate else {"start": mark, "hits": 1, "peak": p})
                if candidate["hits"] >= START_AFTER_VIOLENCE:
                    active = {"start": candidate["start"], "last": max(mark, w.win_end), "peak": candidate["peak"]}
                    candidate, exit_streak = None, 0
            else:
                candidate = None
            continue
        if p >= thr - EXIT_MARGIN:
            active["last"], active["peak"], exit_streak = w.win_end, max(active["peak"], p), 0
        else:
            exit_streak += 1
        if exit_streak >= END_AFTER_NONVIOLENCE or w.win_end - active["start"] > MAX_EVENT_S:
            events.append(active)
            active, exit_streak = None, 0
    if active is not None:
        events.append(active)
    return events


def replay_video(path: Path, model, cfg, device, with_movinet: bool) -> pd.DataFrame:
    from src.infer import run_inference_frames

    need = int(cfg["infer"].get("window_frames", cfg["data"]["num_frames"]))
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 30.0
    buf, rows, idx = [], [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        s = min(1.0, MAX_SEND_SIDE / max(h, w))
        if s < 1:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
        bgr = cv2.imdecode(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1], cv2.IMREAD_COLOR)
        buf = (buf + [cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)])[-need:]
        idx += 1
        if len(buf) == need and (idx - need) % HOP == 0:
            r = run_inference_frames(model, cfg, device, buf, with_boxes=True, with_movinet=with_movinet)
            first = idx - need
            rows.append({"video": path.name, "win_start": first / fps, "win_end": (idx - 1) / fps,
                         "mark": (first + int(r["peak_frame"])) / fps, "prob": r["violence_prob_mean"],
                         "threshold": r["threshold"], "movinet": r["movinet_prob"]})
            if len(rows) % 500 == 0:
                print(f"  {path.name}: {idx / fps / 60:.1f} phút")
    cap.release()
    df = pd.DataFrame(rows)
    df.attrs["seconds"] = idx / fps
    return df


def real_seconds(path: Path, fallback: float) -> float:
    """Recorder sidecar (record_webcam.py) holds the wall-clock length."""
    side = path.with_suffix(".json")
    if side.is_file():
        return float(json.loads(side.read_text(encoding="utf-8")).get("elapsed_s", fallback))
    return fallback


def report(n_events: int, seconds: float, extra: dict) -> dict:
    hours = seconds / 3600
    lo, hi = poisson_rate_ci(n_events, hours)
    out = {"false_alarms": n_events, "hours": round(hours, 3),
           "false_alarms_per_hour": round(n_events / hours, 3) if hours else None,
           "ci95_per_hour": [round(lo, 3), round(hi, 3)], **extra}
    print(f"{n_events} cảnh báo trong {hours:.2f} giờ không bạo lực → "
          f"{out['false_alarms_per_hour']} cảnh báo/giờ (KTC 95%: {lo:.3f}–{hi:.3f})")
    if n_events == 0:
        print(f"Không có cảnh báo nào: chỉ kết luận được tỷ lệ < {hi:.3f}/giờ.")
    return out


def cmd_replay(args) -> None:
    root = project_root()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.from_csv:
        windows = pd.read_csv(args.from_csv)
        seconds = json.loads((Path(args.from_csv).parent / "false_alarms.json").read_text(encoding="utf-8"))["seconds_by_video"]
        ckpt = "?"
    else:
        from src.infer import load_detector
        from src.research.provenance import describe
        from src.utils.config import load_config

        trial = root / "configs" / "webcam_trial.json"
        trial = json.loads(trial.read_text(encoding="utf-8")) if trial.is_file() else {}
        ckpt = Path(args.checkpoint or root / "checkpoints" / trial.get("checkpoint", "final_best.pt"))
        with_movinet = trial.get("ensemble", False) if args.movinet is None else args.movinet
        model, cfg, device = load_detector(ckpt, load_config(root / "configs/default.yaml"))
        parts, seconds = [], {}
        for v in map(Path, args.videos):
            print(f"== {v.name}")
            df = replay_video(v, model, cfg, device, with_movinet)
            seconds[v.name] = real_seconds(v, df.attrs["seconds"])
            parts.append(df)
        windows = pd.concat(parts, ignore_index=True)
        windows.to_csv(out / "windows.csv", index=False)
        (out / "run_info.json").write_text(json.dumps(describe([ckpt], None, videos=args.videos,
                                                               movinet=with_movinet), indent=2), encoding="utf-8")
    events = []
    for name, w in windows.groupby("video", sort=False):
        for e in browser_events(w):
            events.append({"video": name, "start_s": round(e["start"], 2), "end_s": round(e["last"], 2),
                           "peak": round(e["peak"], 4)})
    pd.DataFrame(events, columns=["video", "start_s", "end_s", "peak"]).to_csv(out / "events.csv", index=False)
    res = report(len(events), sum(seconds.values()), {"checkpoint": str(ckpt), "seconds_by_video": seconds,
                                                      "windows": len(windows),
                                                      "per_video": {k: sum(e["video"] == k for e in events) for k in seconds}})
    (out / "false_alarms.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved: {out}")


def cmd_history(args) -> None:
    start, end = datetime.fromisoformat(args.start), datetime.fromisoformat(args.end)
    if end <= start:
        raise SystemExit("--end phải sau --start")
    db = Path(args.db) if args.db else project_root() / "data" / "history.db"
    with sqlite3.connect(db) as conn:
        rows = conn.execute(
            "SELECT created_at, prob, video_path FROM detections WHERE source = 'webcam' "
            "AND pred_class = 'violence' AND created_at >= ? AND created_at < ? ORDER BY created_at",
            (start.isoformat(timespec="seconds"), end.isoformat(timespec="seconds"))).fetchall()
    for r in rows:
        print("  ", *r)
    res = report(len(rows), (end - start).total_seconds(), {"start": args.start, "end": args.end, "db": str(db)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"history_{start:%Y%m%d_%H%M}.json").write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Đo số cảnh báo sai mỗi giờ trên webcam không có bạo lực")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("replay", help="chấm lại video đã quay bằng đúng logic trang Camera")
    r.add_argument("videos", nargs="*")
    r.add_argument("--checkpoint", help="mặc định: checkpoint camera trong configs/webcam_trial.json")
    r.add_argument("--movinet", type=lambda s: s.lower() in ("1", "true", "yes"), default=None,
                   help="bật/tắt MoViNet veto (mặc định: như ứng dụng)")
    r.add_argument("--from-csv", help="windows.csv của lần chạy trước: chỉ chạy lại máy trạng thái")
    r.add_argument("--out", default="reports/research/false_alarms")
    h = sub.add_parser("history", help="đếm sự kiện webcam đã lưu trong lịch sử giữa hai thời điểm")
    h.add_argument("--start", required=True, help="ví dụ 2026-12-06T09:00")
    h.add_argument("--end", required=True)
    h.add_argument("--db", default=None)
    h.add_argument("--out", default="reports/research/false_alarms")
    args = ap.parse_args()
    if args.cmd == "replay" and not args.videos and not args.from_csv:
        ap.error("cần video hoặc --from-csv")
    (cmd_replay if args.cmd == "replay" else cmd_history)(args)


if __name__ == "__main__":
    main()
