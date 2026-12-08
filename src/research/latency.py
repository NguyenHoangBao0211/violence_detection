"""End-to-end latency of the Camera page against a running server.

Plays a video as if it were the camera (frames released at their real time),
and does what web/templates/live.html does: shrink to 640 px, JPEG 0.9,
every 220 ms POST the window to /predict/live, never more than one request
in flight, and jump to the newest frames when the server falls behind. The
browser's event rule (2 hits to start) decides when the alarm shows.

Measured, in wall-clock time on this machine:
  request time   POST -> response (JPEG decode, YOLO, model, network)
  update rate    responses per second the page actually gets
  skipped        share of 8-frame steps never scored because the server lagged
  alarm latency  violence onset captured -> alarm confirmed on screen
                 (onsets: --onset seconds into the video, one per violent part)

  run_web.bat                                   # server on GPU if available
  python -m src.research.latency stream.mp4 --onset 20.0 52.5
  set CUDA_VISIBLE_DEVICES=& run_web.bat ...    # same on CPU only

Smoothing (1.5 s mean) only changes the number shown, not when the event
starts, so it is not added to the alarm latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import requests

from src.research.false_alarms import START_AFTER_VIOLENCE
from src.utils.config import project_root

PREDICT_EVERY_S = 0.220
MAX_SEND_SIDE, JPEG_QUALITY, HOP = 640, 90, 8


def load_stream(path: Path) -> tuple[list[bytes], float]:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 30.0
    jpegs = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        h, w = bgr.shape[:2]
        s = min(1.0, MAX_SEND_SIDE / max(h, w))
        if s < 1:
            bgr = cv2.resize(bgr, (int(w * s), int(h * s)))
        jpegs.append(cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])[1].tobytes())
    cap.release()
    return jpegs, fps


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Đo độ trễ đầu–cuối của trang Camera")
    ap.add_argument("video")
    ap.add_argument("--onset", type=float, nargs="*", default=[], help="giây bắt đầu mỗi đoạn bạo lực")
    ap.add_argument("--url", default="http://127.0.0.1:8001")
    ap.add_argument("--user", default=None)
    ap.add_argument("--password", default=None)
    ap.add_argument("--label", default="run", help="tên lần đo, ví dụ gpu hoặc cpu")
    ap.add_argument("--out", default="reports/research/latency")
    args = ap.parse_args()

    session = requests.Session()
    if args.user:
        session.auth = (args.user, args.password or "")
    health = session.get(f"{args.url}/health", timeout=10).json()
    need = int(health.get("webcam_window_frames") or health.get("window_frames") or 32)
    jpegs, fps = load_stream(Path(args.video))
    print(f"{len(jpegs)} khung @ {fps:.1f} fps, cửa sổ {need} khung; server: {health.get('webcam_checkpoint')}")

    # Warm-up so the first request does not pay for CUDA/YOLO initialisation.
    session.post(f"{args.url}/predict/live", files=[("frames", (f"f{i}.jpg", jpegs[i], "image/jpeg"))
                                                   for i in range(need)], data={"save_history": "0"}, timeout=120)

    t0 = time.perf_counter()
    now = lambda: time.perf_counter() - t0
    available = lambda: min(len(jpegs), int(now() * fps))  # frames the "camera" has delivered
    records, next_start, busy, stop = [], 0, threading.Event(), threading.Event()
    lock = threading.Lock()

    def send(first: int, sent_at: float):
        files = [("frames", (f"f{i}.jpg", jpegs[i], "image/jpeg")) for i in range(first, first + need)]
        try:
            r = session.post(f"{args.url}/predict/live", files=files, data={"save_history": "0"}, timeout=120)
            status, j = r.status_code, (r.json() if r.ok else {})
        except requests.RequestException as exc:
            status, j = f"error: {type(exc).__name__}", {}
            stop.set()
        got = now()
        with lock:
            records.append({"first": first, "sent": sent_at, "received": got, "status": status,
                            "prob": j.get("violence_prob_mean"), "threshold": j.get("threshold"),
                            "server_ms": j.get("latency_ms")})
        busy.clear()

    while not stop.is_set():
        n = available()
        if n >= len(jpegs) and next_start + need > len(jpegs) and not busy.is_set():
            break
        if not busy.is_set() and n - next_start >= need:
            # live.html nextClip(): behind by more than a window -> jump to the newest frames.
            first = n - need if n - next_start > max(24, need) else next_start
            next_start = first + HOP if first == next_start else n
            busy.set()
            threading.Thread(target=send, args=(first, now()), daemon=True).start()
        time.sleep(PREDICT_EVERY_S)
    while busy.is_set():
        time.sleep(0.05)

    records.sort(key=lambda r: r["received"])
    ok = [r for r in records if r["status"] == 200]
    if not ok:
        raise SystemExit(f"Không có yêu cầu nào thành công: {[r['status'] for r in records][:5]}")
    rtt = np.array([r["received"] - r["sent"] for r in ok])
    steps = max(1, (len(jpegs) - need) // HOP + 1)
    duration = len(jpegs) / fps

    alarms, hits = [], 0
    for r in ok:
        hits = hits + 1 if r["prob"] >= r["threshold"] else 0
        if hits == START_AFTER_VIOLENCE:
            alarms.append({"capture_s": (r["first"] + need) / fps, "shown_s": r["received"]})
    latencies = []
    for onset in args.onset:
        after = [a for a in alarms if a["shown_s"] >= onset]
        latencies.append(round(after[0]["shown_s"] - onset, 2) if after else None)

    if stop.is_set():
        print(f"Server ngắt kết nối sau {len(ok)} yêu cầu thành công, ở giây {records[-1]['sent']:.1f}.")
    res = {
        "label": args.label, "server_crashed": stop.is_set(), "video": args.video, "checkpoint": health.get("webcam_checkpoint"),
        "device": health.get("webcam_device"),
        "window_frames": need, "requests": len(ok), "errors": len(records) - len(ok),
        "request_ms_p50": round(float(np.median(rtt)) * 1000), "request_ms_p95": round(float(np.percentile(rtt, 95)) * 1000),
        "server_ms_p50": round(float(np.median([r["server_ms"] for r in ok]))),
        "updates_per_s": round(len(ok) / duration, 2), "target_updates_per_s": round(1 / PREDICT_EVERY_S, 2),
        "skipped_share": round(1 - len(ok) / steps, 3),
        "alarm_latency_s": latencies, "alarms_shown_at_s": [round(a["shown_s"], 2) for a in alarms],
    }
    out = project_root() / args.out
    out.mkdir(parents=True, exist_ok=True)
    (out / f"latency_{args.label}.json").write_text(json.dumps({**res, "records": records}, indent=2), encoding="utf-8")
    print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
