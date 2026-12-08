"""Góp ý 2 từ lịch sử ứng dụng: so sánh 4 luật tổng hợp trên các video đã tải lên, dùng xác suất cửa sổ
đã lưu (reports/outputs/api/*/prediction.json) và nhãn thời điểm do 2 người gán độc lập.
Chạy trong thư mục reports/gop_y_2:
  python gop_y_2_tu_lich_su.py tao-mau            -> tạo nhan_nguoi_A.csv, nhan_nguoi_B.csv, danh_sach_video.csv
  python gop_y_2_tu_lich_su.py danh-gia           -> đọc 2 file nhãn, in và lưu ket_qua_gop_y_2.md / .json
Chỉ đọc dữ liệu ứng dụng, không sửa gì."""
import csv, glob, json, math, os, sqlite3, sys
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
REP = os.path.join(ROOT, "reports")

def wilson(k, n, z=1.96):
    if n == 0: return (float("nan"),) * 2
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)); return (c-h)/d, (c+h)/d

def load_runs():
    """Mỗi video (tên tệp) lấy lượt chạy gần nhất với ngưỡng 0,5 (cấu hình triển khai)."""
    m = json.load(open(os.path.join(REP, "error_analysis", "upload_runs_matched.json"), encoding="utf-8"))
    dirs = {os.path.basename(os.path.dirname(f)): f for f in glob.glob(os.path.join(REP, "outputs", "api", "*", "prediction.json"))}
    db = sqlite3.connect("file:" + os.path.join(ROOT, "data", "history.db") + "?mode=ro", uri=True)
    best = {}
    for x in m:
        if x["th"] != 0.5: continue
        f = next((v for k, v in dirs.items() if k.endswith(x["pid"])), None)
        if not f: continue
        ca, vp = db.execute("select created_at, video_path from detections where id=?", (x["hid"],)).fetchone()
        if x["file"] not in best or ca > best[x["file"]]["created_at"]:
            best[x["file"]] = {"file": x["file"], "hid": x["hid"], "created_at": ca, "video_path": vp, "pred_json": f, "dur": x["dur"]}
    return best

def cmd_tao_mau():
    runs = load_runs()
    rows = sorted(runs.values(), key=lambda r: r["created_at"])
    with open("danh_sach_video.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["video", "ma_lich_su", "thoi_gian_chay", "thoi_luong_s", "video_xem_lai"])
        for r in rows: w.writerow([r["file"], r["hid"], r["created_at"], f"{r['dur']:.1f}", r["video_path"]])
    for who in ("A", "B"):
        fn = f"nhan_nguoi_{who}.csv"
        if os.path.exists(fn) and any((r.get("start_s") or "").strip() for r in csv.DictReader(open(fn, encoding="utf-8-sig"))):
            print(f"{fn} đã có nhãn, không ghi đè"); continue
        with open(fn, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f); w.writerow(["video", "start_s", "end_s", "ghi_chu"])
            for r in rows: w.writerow([r["file"], "", "", ""])
    print(f"{len(rows)} video. Mỗi người mở file nhan_nguoi_X.csv của mình, xem video (trang Lịch sử hoặc cột video_xem_lai),")
    print("mỗi đoạn bạo lực ghi một dòng: video, giây bắt đầu, giây kết thúc. Video không có bạo lực: để trống.")

def read_labels(fn):
    ev = {}
    for r in csv.DictReader(open(fn, encoding="utf-8-sig")):
        v = r["video"].strip(); ev.setdefault(v, [])
        s, e = (r.get("start_s") or "").replace(",", ".").strip(), (r.get("end_s") or "").replace(",", ".").strip()
        if s and e: ev[v].append((float(s), float(e)))
    return ev

def merge(iv):
    out = []
    for s, e in sorted(iv):
        if out and s <= out[-1][1]: out[-1] = (out[-1][0], max(out[-1][1], e))
        else: out.append((s, e))
    return out

def kappa(a, b):
    n = len(a); po = sum(x == y for x, y in zip(a, b)) / n; pa = sum(a) / n; pb = sum(b) / n
    pe = pa*pb + (1-pa)*(1-pb); return (po - pe) / (1 - pe) if pe < 1 else 1.0

def longest(p, t):
    b = c = 0
    for v in p:
        c = c + 1 if v >= t else 0; b = max(b, c)
    return b
def majority(p):
    pos = sum(v >= 0.5 for v in p); neg = len(p) - pos
    return int(pos > neg) if pos != neg else int(sum(p)/len(p) >= 0.5)
def wmean(p): return sum(v*v for v in p) / sum(p) if sum(p) > 0 else 0.0
# Tham số chọn trên tập xác thực công khai (bài báo, Mục VI-C): k = 5, tau = 0,8; max dùng tau = 0,9; trung bình có trọng số tau = 0,5
RULES = {"Đa số (hiện hành)": (majority, 0.5, 1), "k = 5 liên tiếp, τ = 0,8": (lambda p: int(longest(p, 0.8) >= 5), 0.8, 5),
         "Max, τ = 0,9": (lambda p: int(max(p) >= 0.9), 0.9, 1), "Trung bình có trọng số, τ = 0,5": (lambda p: int(wmean(p) >= 0.5), 0.5, 1)}

def segments(p, times, win, tau, kmin):
    out, run = [], []
    for i, v in enumerate(list(p) + [-1]):
        if v >= tau: run.append(i)
        else:
            if len(run) >= kmin: out.append((times[run[0]] - win, times[run[-1]], times[run[kmin-1]]))
            run = []
    return out

def mcnemar(y, a, b):
    ca = [x == t for x, t in zip(a, y)]; cb = [x == t for x, t in zip(b, y)]
    n01 = sum(p and not q for p, q in zip(ca, cb)); n10 = sum(q and not p for p, q in zip(ca, cb)); n = n01 + n10
    if n == 0: return n01, n10, 1.0
    k = min(n01, n10); return n01, n10, min(1.0, 2 * sum(math.comb(n, i) for i in range(k+1)) / 2**n)

def cmd_danh_gia():
    runs = load_runs(); A = read_labels("nhan_nguoi_A.csv"); B = read_labels("nhan_nguoi_B.csv")
    vids = [v for v in runs if v in A and v in B]
    sa, sb, va, vb, data = [], [], [], [], []
    for v in vids:
        d = json.load(open(runs[v]["pred_json"], encoding="utf-8")); p, t = d["clip_probs"], d["clip_times"]
        fps = d.get("fps") or 30; win = 16 / fps; dur = d.get("duration_s") or runs[v]["dur"]
        ia, ib = merge(A[v]), merge(B[v])
        grid = [i * 0.5 + 0.25 for i in range(int(dur / 0.5))]
        sa += [int(any(s <= g < e for s, e in ia)) for g in grid]; sb += [int(any(s <= g < e for s, e in ib)) for g in grid]
        va.append(int(bool(ia))); vb.append(int(bool(ib)))
        gt = merge(ia + ib)
        data.append({"v": v, "p": p, "t": t, "win": win, "dur": dur, "gt": gt, "y": int(bool(gt))})
    y = [d["y"] for d in data]; ev = sum(len(d["gt"]) for d in data)
    neg_h = sum(d["dur"] - sum(e - s for s, e in d["gt"]) for d in data) / 3600
    res = {}; preds = {}
    for name, (fn, tau, kmin) in RULES.items():
        yh = [fn(d["p"]) for d in data]; preds[name] = yh
        tp = sum(a == 1 and b == 1 for a, b in zip(y, yh)); tn = sum(a == 0 and b == 0 for a, b in zip(y, yh))
        fp = sum(a == 0 and b == 1 for a, b in zip(y, yh)); fn_ = sum(a == 1 and b == 0 for a, b in zip(y, yh))
        hit, delays, fseg = 0, [], 0
        for d, h in zip(data, yh):
            segs = segments(d["p"], d["t"], d["win"], tau, kmin) if h else []
            for s, e in d["gt"]:
                ov = [g for g in segs if g[0] < e and g[1] > s]
                if ov: hit += 1; delays.append(max(0.0, min(g[2] for g in ov) - s))
            fseg += sum(1 for g in segs if not any(g[0] < e and g[1] > s for s, e in d["gt"]))
        n = len(y); pr = tp/(tp+fp) if tp+fp else 0; rc = tp/(tp+fn_) if tp+fn_ else 0
        res[name] = {"n": n, "TP": tp, "FN": fn_, "FP": fp, "TN": tn, "accuracy": (tp+tn)/n, "accuracy_ci": wilson(tp+tn, n),
                     "recall": rc, "specificity": tn/(tn+fp) if tn+fp else 0, "f1": 2*pr*rc/(pr+rc) if pr+rc else 0,
                     "event_recall": hit/ev if ev else float("nan"), "delay_median_s": sorted(delays)[len(delays)//2] if delays else None,
                     "false_segments_per_hour": fseg/neg_h if neg_h else None}
    base = list(RULES)[0]
    for name in list(RULES)[1:]: res[name]["mcnemar_vs_majority"] = mcnemar(y, preds[base], preds[name])
    S = {"n_video": len(data), "n_violent": sum(y), "events": ev, "minutes": sum(d["dur"] for d in data)/60,
         "kappa_0.5s": kappa(sa, sb), "kappa_video": kappa(va, vb), "results": res}
    json.dump(S, open("ket_qua_gop_y_2.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    L = [f"{S['n_video']} video ({S['n_violent']} có bạo lực, {ev} đoạn), tổng {S['minutes']:.1f} phút; kappa theo 0,5 s = {S['kappa_0.5s']:.3f}, kappa nhãn video = {S['kappa_video']:.3f}", "",
         "| Luật | Acc [KTC 95%] | Rec | Spec | F1 | Recall sự kiện | Trễ (s) | Đoạn sai/giờ | McNemar so với đa số |", "|---|---|---|---|---|---|---|---|---|"]
    for name, r in res.items():
        mc = r.get("mcnemar_vs_majority"); ci = r["accuracy_ci"]
        L.append(f"| {name} | {r['accuracy']:.3f} [{ci[0]:.3f}; {ci[1]:.3f}] | {r['recall']:.3f} | {r['specificity']:.3f} | {r['f1']:.3f} | "
                 f"{r['event_recall']:.3f} | {r['delay_median_s'] if r['delay_median_s'] is not None else '–'} | "
                 f"{r['false_segments_per_hour']:.1f} | {'' if not mc else f'{mc[0]}/{mc[1]}; p = {mc[2]:.3f}'} |")
    open("ket_qua_gop_y_2.md", "w", encoding="utf-8").write("\n".join(L)); print("\n".join(L))

if __name__ == "__main__":
    cmd_tao_mau() if len(sys.argv) > 1 and sys.argv[1] == "tao-mau" else cmd_danh_gia()
