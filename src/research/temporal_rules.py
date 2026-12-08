"""Compare temporal aggregation rules on long videos with event timestamps.

Rules turn window probabilities p_1..p_n (threshold tau) into a decision:
  majority       share of windows with p >= tau is above 1/2 (upload page;
                 a tie falls back to mean p >= 0.5)
  k_consecutive  k windows in a row with p >= tau
  max            max p >= tau
  weighted_mean  sum(w p) / sum(w) >= tau with w = p, so confident windows
                 weigh more; it lies between the mean and the max
Video level: the rule over all windows of the video, against "the video
contains at least one annotated event".
Event level: the rule over the last L windows (k for k_consecutive), applied
causally at every window as a live camera would. Runs of positive decisions,
merged when closer than --merge-gap seconds, are the alarms. Reported per
rule: event recall, event precision/F1, false alarms per hour of
non-violent time (exact Poisson CI), median delay from event onset to the
first alarm, and second-level F1.

Parameters are chosen on validation videos (split == "val") and then fixed
on test. Without a val split, grouped cross-validation is used: each fold's
videos are scored with parameters chosen on the other folds.

Annotations: CSV video,annotator,start_s,end_s, one row per event; a video an
annotator watched and found calm has one row with empty start_s/end_s
(reports/label_review/annotate_events.html writes this). With two annotators the script
reports Cohen's kappa on 0.5 s bins and onset/offset differences, and builds
the reference from their intersection (or --consensus union, or rows of an
annotator named "adjudicated", which take precedence).

  python -m src.research.temporal_rules reports/research/long_videos \
      --annotations data/long_videos/annotations.csv --checkpoint checkpoints/base_best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.research.stats import bootstrap, ci, cohen_kappa, mcnemar, poisson_rate_ci, wilson

RULES = ("majority", "k_consecutive", "max", "weighted_mean")
TAUS = np.round(np.arange(0.30, 0.951, 0.05), 2)
SPANS = range(1, 9)
BIN_S = 0.5
TOL_S = 1.0  # an alarm this close to an event still counts as hitting it


# ---------------------------------------------------------------- rules
def longest_run(hits: np.ndarray) -> int:
    best = run = 0
    for h in hits:
        run = run + 1 if h else 0
        best = max(best, run)
    return best


def video_label(rule: str, p: np.ndarray, tau: float, k: int = 1) -> int:
    p = np.asarray(p, dtype=float)
    if rule == "majority":
        violent = int((p >= tau).sum())
        calm = len(p) - violent
        return int(violent > calm) if violent != calm else int(p.mean() >= 0.5)
    if rule == "k_consecutive":
        return int(longest_run(p >= tau) >= k)
    if rule == "max":
        return int(p.max() >= tau)
    if rule == "weighted_mean":
        return int((p * p).sum() / max(p.sum(), 1e-9) >= tau)
    raise ValueError(rule)


def window_decisions(rule: str, p: np.ndarray, tau: float, span: int) -> np.ndarray:
    """Causal decision at each window from the last `span` windows."""
    p = np.asarray(p, dtype=float)
    out = np.zeros(len(p), dtype=bool)
    for i in range(len(p)):
        w = p[max(0, i - span + 1): i + 1]
        if rule == "majority":
            out[i] = (w >= tau).mean() > 0.5
        elif rule == "k_consecutive":
            out[i] = len(w) == span and bool((w >= tau).all())
        elif rule == "max":
            out[i] = w.max() >= tau
        elif rule == "weighted_mean":
            out[i] = (w * w).sum() / max(w.sum(), 1e-9) >= tau
    return out


def alarms(rule: str, win: pd.DataFrame, tau: float, span: int, merge_gap: float) -> list[dict]:
    """Alarm segments {start, end, detect}: `detect` is when the rule first fired."""
    p, starts, ends = win.prob.to_numpy(), win.start_s.to_numpy(), win.end_s.to_numpy()
    dec = window_decisions(rule, p, tau, span)
    segs: list[dict] = []
    for i in np.flatnonzero(dec):
        first = max(0, i - span + 1)
        seg = {"start": float(starts[first]), "end": float(ends[i]), "detect": float(ends[i])}
        if segs and seg["start"] - segs[-1]["end"] <= merge_gap:
            segs[-1]["end"] = max(segs[-1]["end"], seg["end"])
        else:
            segs.append(seg)
    return segs


# ---------------------------------------------------------------- scoring
@dataclass
class Counts:
    """Per-video tallies; they add up, so folds and bootstrap resamples sum them."""
    events: int = 0
    detected: int = 0
    alarms: int = 0
    false_alarms: int = 0
    calm_s: float = 0.0
    delays: list = field(default_factory=list)
    tp_bins: int = 0
    fp_bins: int = 0
    fn_bins: int = 0

    def __add__(self, o: "Counts") -> "Counts":
        return Counts(self.events + o.events, self.detected + o.detected, self.alarms + o.alarms,
                      self.false_alarms + o.false_alarms, self.calm_s + o.calm_s, self.delays + o.delays,
                      self.tp_bins + o.tp_bins, self.fp_bins + o.fp_bins, self.fn_bins + o.fn_bins)


def overlaps(a: dict | tuple, b: dict | tuple, tol: float = TOL_S) -> bool:
    a0, a1 = (a["start"], a["end"]) if isinstance(a, dict) else a
    b0, b1 = (b["start"], b["end"]) if isinstance(b, dict) else b
    return a0 <= b1 + tol and b0 <= a1 + tol


def raster(events, duration: float) -> np.ndarray:
    bins = np.zeros(int(np.ceil(duration / BIN_S)), dtype=bool)
    centres = (np.arange(len(bins)) + 0.5) * BIN_S
    for s, e in events:
        bins |= (centres >= s) & (centres < e)
    return bins


def score_video(segs: list[dict], truth: list[tuple], duration: float) -> Counts:
    c = Counts(events=len(truth), alarms=len(segs))
    for ev in truth:
        hits = [s for s in segs if overlaps(s, ev)]
        if hits:
            c.detected += 1
            c.delays.append(max(0.0, min(s["detect"] for s in hits) - ev[0]))
    c.false_alarms = sum(1 for s in segs if not any(overlaps(s, ev) for ev in truth))
    c.calm_s = max(0.0, duration - sum(e - s for s, e in truth))
    pred, gt = raster([(s["start"], s["end"]) for s in segs], duration), raster(truth, duration)
    c.tp_bins, c.fp_bins, c.fn_bins = int((pred & gt).sum()), int((pred & ~gt).sum()), int((~pred & gt).sum())
    return c


def summarize(c: Counts) -> dict:
    recall = c.detected / c.events if c.events else float("nan")
    precision = (c.alarms - c.false_alarms) / c.alarms if c.alarms else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    hours = c.calm_s / 3600
    lo, hi = poisson_rate_ci(c.false_alarms, hours)
    bins = c.tp_bins + c.fp_bins + c.fn_bins
    return {
        "events": c.events, "detected": c.detected, "alarms": c.alarms, "false_alarms": c.false_alarms,
        "event_recall": recall, "event_recall_ci": wilson(c.detected, c.events),
        "event_precision": precision, "event_f1": 0.0 if np.isnan(f1) else f1,
        "false_alarms_per_hour": c.false_alarms / hours if hours else float("nan"),
        "false_alarms_per_hour_ci": (lo, hi), "calm_hours": hours,
        "median_delay_s": float(np.median(c.delays)) if c.delays else float("nan"),
        "second_f1": 2 * c.tp_bins / (2 * c.tp_bins + c.fp_bins + c.fn_bins) if bins else float("nan"),
    }


def event_f1(c: Counts) -> float:
    return summarize(c)["event_f1"]


def macro_f1(y: np.ndarray, pred: np.ndarray) -> float:
    out = []
    for cls in (0, 1):
        tp = np.sum((pred == cls) & (y == cls))
        denom = 2 * tp + np.sum((pred == cls) & (y != cls)) + np.sum((pred != cls) & (y == cls))
        out.append(2 * tp / denom if denom else 0.0)
    return float(np.mean(out))


# ---------------------------------------------------------------- annotations
def load_annotations(path: Path) -> dict[str, dict[str, list[tuple]]]:
    """{video: {annotator: [(start, end), ...]}}; a calm video maps to []."""
    df = pd.read_csv(path, dtype={"video": str, "annotator": str})
    out: dict[str, dict[str, list[tuple]]] = {}
    for r in df.itertuples():
        events = out.setdefault(Path(r.video).name, {}).setdefault(r.annotator, [])
        if pd.notna(r.start_s) and pd.notna(r.end_s):
            s, e = float(r.start_s), float(r.end_s)
            if e <= s:
                raise SystemExit(f"{r.video} ({r.annotator}): end_s phải lớn hơn start_s")
            events.append((s, e))
    return out


def bins_to_events(bins: np.ndarray) -> list[tuple]:
    events, start = [], None
    for i, b in enumerate(list(bins) + [False]):
        if b and start is None:
            start = i
        elif not b and start is not None:
            events.append((start * BIN_S, i * BIN_S))
            start = None
    return events


def agreement(ann: dict, durations: dict[str, float]) -> dict:
    """Kappa on 0.5 s bins and onset/offset differences between two annotators."""
    people = sorted({a for v in ann.values() for a in v if a != "adjudicated"})
    if len(people) < 2:
        return {"annotators": people, "note": "cần hai người gán nhãn độc lập"}
    a, b = people[:2]
    xa, xb, onset, offset, per_video, label_agree, n_both = [], [], [], [], {}, 0, 0
    for video, by in ann.items():
        if a not in by or b not in by or video not in durations:
            continue
        n_both += 1
        ra, rb = raster(by[a], durations[video]), raster(by[b], durations[video])
        xa.append(ra)
        xb.append(rb)
        per_video[video] = cohen_kappa(ra, rb)
        label_agree += int(bool(by[a]) == bool(by[b]))
        for ev in by[a]:
            match = [o for o in by[b] if overlaps(ev, o, 0.0)]
            if match:
                o = max(match, key=lambda o: min(ev[1], o[1]) - max(ev[0], o[0]))
                onset.append(abs(ev[0] - o[0]))
                offset.append(abs(ev[1] - o[1]))
    if not n_both:
        return {"annotators": [a, b], "note": "không có video nào được cả hai gán nhãn"}
    xa, xb = np.concatenate(xa), np.concatenate(xb)
    return {
        "annotators": [a, b], "videos_both": n_both,
        "kappa_bins": cohen_kappa(xa, xb),
        "video_label_agreement": label_agree / n_both,
        "median_onset_diff_s": float(np.median(onset)) if onset else None,
        "median_offset_diff_s": float(np.median(offset)) if offset else None,
        "matched_events": len(onset),
        "kappa_per_video": per_video,
    }


def reference(ann: dict, durations: dict[str, float], mode: str) -> dict[str, list[tuple]]:
    out = {}
    for video, by in ann.items():
        if video not in durations:
            continue
        if "adjudicated" in by:
            out[video] = by["adjudicated"]
            continue
        people = sorted(by)
        if len(people) == 1:
            out[video] = by[people[0]]
            continue
        rs = [raster(by[p], durations[video]) for p in people[:2]]
        out[video] = bins_to_events(rs[0] & rs[1] if mode == "intersection" else rs[0] | rs[1])
    return out


# ---------------------------------------------------------------- selection
def grid(rule: str, level: str):
    if rule == "majority" and level == "video":
        return [(0.5, 1)]  # the deployed rule, no free parameter
    spans = [1] if level == "video" and rule in ("max", "weighted_mean") else SPANS
    return list(product(TAUS, spans))


def choose(rule: str, level: str, videos: list[dict], merge_gap: float) -> tuple[float, int]:
    best, best_score = None, -1.0
    for tau, span in grid(rule, level):
        if level == "video":
            y = np.array([v["label"] for v in videos])
            pred = np.array([video_label(rule, v["win"].prob.to_numpy(), tau, span) for v in videos])
            score = macro_f1(y, pred)
        else:
            total = Counts()
            for v in videos:
                total += score_video(alarms(rule, v["win"], tau, span, merge_gap), v["truth"], v["duration"])
            score = event_f1(total)
        if score > best_score + 1e-12:
            best, best_score = (float(tau), int(span)), score
    return best


def folds_for(videos: list[dict], n_folds: int) -> list[tuple[list[dict], list[dict]]]:
    if any(v["split"] == "val" for v in videos) and any(v["split"] == "test" for v in videos):
        return [([v for v in videos if v["split"] == "val"], [v for v in videos if v["split"] == "test"])]
    groups = sorted({v["group"] for v in videos})
    n_folds = max(2, min(n_folds, len(groups)))
    order = np.random.default_rng(0).permutation(groups)
    fold_of = {g: i % n_folds for i, g in enumerate(order)}
    return [([v for v in videos if fold_of[v["group"]] != f], [v for v in videos if fold_of[v["group"]] == f])
            for f in range(n_folds)]


# ---------------------------------------------------------------- main
def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="So sánh luật tổng hợp theo thời gian trên video dài có nhãn sự kiện")
    ap.add_argument("pred_dir", help="thư mục kết quả của src.research.eval_checkpoints")
    ap.add_argument("--annotations", required=True)
    ap.add_argument("--checkpoint", default=None, help="checkpoint cần xét (mặc định: cái đầu tiên)")
    ap.add_argument("--consensus", default="intersection", choices=["intersection", "union"])
    ap.add_argument("--merge-gap", type=float, default=1.0, help="gộp hai cảnh báo cách nhau ít hơn số giây này")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", default=None, help="mặc định: <pred_dir>/temporal_rules")
    args = ap.parse_args()

    pred_dir = Path(args.pred_dir)
    win = pd.read_csv(pred_dir / "window_predictions.csv")
    vids = pd.read_csv(pred_dir / "video_predictions.csv")
    ckpt = args.checkpoint or vids.checkpoint.iloc[0]
    if ckpt not in set(vids.checkpoint):  # accept the file name or any spelling of the path
        same = [c for c in set(vids.checkpoint) if Path(c).name == Path(ckpt).name]
        if len(same) != 1:
            raise SystemExit(f"Không có {ckpt}; có: {sorted(set(vids.checkpoint))}")
        ckpt = same[0]
    win, vids = win[win.checkpoint == ckpt], vids[vids.checkpoint == ckpt]
    vids = vids.assign(video=vids.path.map(lambda p: Path(p).name))
    durations = dict(zip(vids.video, vids.duration_s))

    ann = load_annotations(Path(args.annotations))
    agree = agreement(ann, durations)
    truth = reference(ann, durations, args.consensus)
    missing = sorted(set(vids.video) - set(truth))
    if missing:
        print(f"CẢNH BÁO: {len(missing)} video chưa có nhãn, bị bỏ qua: {missing[:5]}")
    videos = []
    for r in vids[vids.video.isin(truth)].itertuples():
        videos.append({"video": r.video, "group": r.group_id, "split": getattr(r, "split", "test"),
                       "duration": float(r.duration_s), "truth": truth[r.video],
                       "label": int(bool(truth[r.video])),
                       "win": win[win.path == r.path].sort_values("start_s")})
    if len(videos) < 10:
        print(f"CẢNH BÁO: chỉ {len(videos)} video có nhãn; góp ý yêu cầu ít nhất vài chục.")
    if not videos:
        raise SystemExit("Không có video nào vừa có dự đoán vừa có nhãn.")

    folds = folds_for(videos, args.folds)
    scheme = "val → test" if len(folds) == 1 else f"{len(folds)}-fold CV theo nhóm"
    results, per_video = {}, {}
    for rule in RULES:
        vid_pred, ev_counts, chosen = {}, {}, []
        for tune, test in folds:
            tau_v, k_v = choose(rule, "video", tune, args.merge_gap)
            tau_e, span_e = choose(rule, "event", tune, args.merge_gap)
            chosen.append({"video": [tau_v, k_v], "event": [tau_e, span_e]})
            for v in test:
                vid_pred[v["video"]] = video_label(rule, v["win"].prob.to_numpy(), tau_v, k_v)
                ev_counts[v["video"]] = score_video(alarms(rule, v["win"], tau_e, span_e, args.merge_gap),
                                                    v["truth"], v["duration"])
        per_video[rule] = (vid_pred, ev_counts)
        tested = [v for _, t in folds for v in t]
        y = np.array([v["label"] for v in tested])
        pred = np.array([vid_pred[v["video"]] for v in tested])
        total = Counts()
        for c in ev_counts.values():
            total += c
        results[rule] = {"params": chosen, "video": {"macro_f1": macro_f1(y, pred),
                                                     "accuracy": float((y == pred).mean()), "n": len(y)},
                         "event": summarize(total)}

    # Paired comparisons with the deployed majority rule, on the same videos.
    tested = [v for _, t in folds for v in t]
    groups = np.array([v["group"] for v in tested])
    y = np.array([v["label"] for v in tested])
    ref_vid, ref_ev = per_video["majority"]
    for rule in RULES:
        if rule == "majority":
            continue
        vid, ev = per_video[rule]
        a = np.array([vid[v["video"]] for v in tested])
        b = np.array([ref_vid[v["video"]] for v in tested])
        results[rule]["vs_majority_mcnemar_p"] = mcnemar(y, a, b)["p_value"]

        def diff(idx, ev=ev):
            ca, cb = Counts(), Counts()
            for i in idx:
                ca += ev[tested[i]["video"]]
                cb += ref_ev[tested[i]["video"]]
            return event_f1(ca) - event_f1(cb)
        samples = bootstrap(diff, groups, args.n_boot)
        results[rule]["vs_majority_event_f1_delta"] = diff(np.arange(len(tested)))
        results[rule]["vs_majority_event_f1_ci"] = ci(samples)

    out = Path(args.out) if args.out else pred_dir / "temporal_rules"
    out.mkdir(parents=True, exist_ok=True)
    report = {"checkpoint": ckpt, "videos": len(tested), "with_events": int(y.sum()),
              "scheme": scheme, "consensus": args.consensus, "merge_gap_s": args.merge_gap,
              "agreement": agree, "rules": results}
    (out / "temporal_rules.json").write_text(json.dumps(report, indent=2, ensure_ascii=False, default=float),
                                             encoding="utf-8")
    rows = []
    for rule in RULES:
        vid, ev = per_video[rule]
        for v in tested:
            s = summarize(ev[v["video"]])
            rows.append({"rule": rule, "video": v["video"], "group_id": v["group"], "label": v["label"],
                         "pred_video": vid[v["video"]], "events": s["events"], "detected": s["detected"],
                         "alarms": s["alarms"], "false_alarms": s["false_alarms"]})
    pd.DataFrame(rows).to_csv(out / "per_video.csv", index=False)

    fmt = lambda x: "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.3f}"
    lines = [f"# Luật tổng hợp — {Path(ckpt).name}", "",
             f"{len(tested)} video ({int(y.sum())} có sự kiện), chọn tham số: {scheme}, "
             f"nhãn chuẩn: {args.consensus}.", ""]
    if "kappa_bins" in agree:
        lines += [f"Đồng thuận {agree['annotators'][0]}–{agree['annotators'][1]} trên {agree['videos_both']} video: "
                  f"kappa (ô 0,5 s) = {agree['kappa_bins']:.3f}, cùng nhãn video {agree['video_label_agreement']:.3f}, "
                  f"lệch mốc bắt đầu/kết thúc trung vị {fmt(agree['median_onset_diff_s'])}/"
                  f"{fmt(agree['median_offset_diff_s'])} s.", ""]
    else:
        lines += [f"Đồng thuận: {agree.get('note')}", ""]
    lines += ["| Luật | Macro-F1 video | Recall sự kiện [KTC] | Precision sự kiện | F1 sự kiện | ΔF1 so với đa số [KTC] "
              "| Cảnh báo sai/giờ [KTC] | Trễ trung vị (s) | F1 theo giây | McNemar p |",
              "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for rule in RULES:
        r, e = results[rule], results[rule]["event"]
        delta = (f"{r['vs_majority_event_f1_delta']:+.3f} [{r['vs_majority_event_f1_ci'][0]:+.3f}; "
                 f"{r['vs_majority_event_f1_ci'][1]:+.3f}]") if "vs_majority_event_f1_delta" in r else "–"
        lines.append(
            f"| {rule} | {fmt(r['video']['macro_f1'])} "
            f"| {fmt(e['event_recall'])} [{fmt(e['event_recall_ci'][0])}; {fmt(e['event_recall_ci'][1])}] "
            f"| {fmt(e['event_precision'])} | {fmt(e['event_f1'])} | {delta} "
            f"| {fmt(e['false_alarms_per_hour'])} [{fmt(e['false_alarms_per_hour_ci'][0])}; "
            f"{fmt(e['false_alarms_per_hour_ci'][1])}] | {fmt(e['median_delay_s'])} | {fmt(e['second_f1'])} "
            f"| {fmt(r.get('vs_majority_mcnemar_p'))} |")
    lines += ["", "Tham số (τ, k hoặc L) chọn ở mỗi fold: "
              + "; ".join(f"{rule}: {results[rule]['params']}" for rule in RULES)]
    (out / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nsaved: {out}")


if __name__ == "__main__":
    main()
