"""Góp ý 2 – phần không cần nhãn: so sánh hành vi của 4 luật gộp trên 26 video đã chọn,
dùng xác suất cửa sổ ứng dụng đã lưu. Không dùng nhãn người, không đo độ chính xác.
Chạy: python hanh_vi_luat.py  -> hanh_vi_luat.json / .md"""
import csv, json, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gop_y_2_tu_lich_su import load_runs, RULES, segments, kappa
runs = load_runs()
vids = [r["video"] for r in csv.DictReader(open("danh_sach_video.csv", encoding="utf-8-sig"))]
data = []
for v in vids:
    d = json.load(open(runs[v]["pred_json"], encoding="utf-8")); p, t = d["clip_probs"], d["clip_times"]
    fps = d.get("fps") or 30; dur = d.get("duration_s") or runs[v]["dur"]
    data.append({"v": v, "p": p, "t": t, "win": 16 / fps, "dur": dur})
H = sum(d["dur"] for d in data) / 3600
names = list(RULES); base = names[0]; pred = {}; out = {}
for name, (fn, tau, kmin) in RULES.items():
    yh = [fn(d["p"]) for d in data]; pred[name] = yh
    segs = [segments(d["p"], d["t"], d["win"], tau, kmin) if h else [] for d, h in zip(data, yh)]
    ns = sum(len(s) for s in segs)
    flagged_s = sum(sum(max(0, min(g[1], d["dur"]) - max(g[0], 0)) for g in s) for d, s in zip(data, segs))
    out[name] = {"violent_videos": sum(yh), "segments": ns, "segments_per_hour": ns / H,
                 "single_window_segments": sum(1 for s in segs for g in s if g[0] + data[0]["win"] >= g[1] - 1e-6),
                 "flagged_fraction_of_time": flagged_s / (H * 3600)}
for name in names:
    a, b = pred[base], pred[name]
    out[name]["agree_with_majority"] = sum(x == y for x, y in zip(a, b))
    out[name]["only_majority_violent"] = sum(x == 1 and y == 0 for x, y in zip(a, b))
    out[name]["only_rule_violent"] = sum(x == 0 and y == 1 for x, y in zip(a, b))
    out[name]["kappa_vs_majority"] = kappa(a, b) if name != base else 1.0
per_video = [{"video": d["v"], "dur_s": round(d["dur"], 1), "n_windows": len(d["p"]), "p_max": round(max(d["p"]), 3),
              **{n: pred[n][i] for n in names}} for i, d in enumerate(data)]
S = {"n_video": len(data), "minutes": H * 60, "median_dur_s": sorted(d["dur"] for d in data)[len(data)//2],
     "windows": sum(len(d["p"]) for d in data), "rules": out, "per_video": per_video}
json.dump(S, open("hanh_vi_luat.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps({k: v for k, v in S.items() if k != "per_video"}, ensure_ascii=False, indent=1))
for r in per_video: print(r)
