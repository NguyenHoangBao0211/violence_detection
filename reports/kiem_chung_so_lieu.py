"""Kiểm chứng số liệu bổ sung cho bài báo (câu 3, câu 4, ý 3(e) của phản biện rr1746).
Chạy trong thư mục reports/:  python kiem_chung_so_lieu.py [đường_dẫn_clip_giua_val.csv]
Chỉ đọc dữ liệu, không ghi gì."""
import csv, glob, json, math, os, sqlite3, sys, datetime as dt

def wilson(k, n, z=1.96):
    p = k / n; d = 1 + z*z/n; c = p + z*z/(2*n); h = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n)); return (c-h)/d, (c+h)/d

# ---- Câu 3: từng nguồn trên tập xác thực (file clip_giua_val.csv từ notebook danh_gia_bieu_do trên Kaggle)
if len(sys.argv) > 1:
    rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
    print("== CÂU 3: tập xác thực, ngưỡng 0,5")
    for s in ["airtlab", "rlvs", "rwf2000", None]:
        rs = [r for r in rows if s is None or r["source"] == s]
        y = [int(r["label"]) for r in rs]; yh = [int(float(r["prob"]) >= 0.5) for r in rs]
        tp = sum(a == 1 and b == 1 for a, b in zip(y, yh)); tn = sum(a == 0 and b == 0 for a, b in zip(y, yh))
        fp = sum(a == 0 and b == 1 for a, b in zip(y, yh)); fn = sum(a == 1 and b == 0 for a, b in zip(y, yh))
        lo, hi = wilson(tp + tn, len(rs))
        print(f"  {s or 'toàn tập':9s} n={len(rs):3d} acc={(tp+tn)/len(rs):.3f} [{lo:.3f}; {hi:.3f}]  TP={tp} FN={fn} FP={fp} TN={tn}")

# ---- Câu 4: luật đa số so với k = 5 liên tiếp, tau = 0,8 trên xác suất cửa sổ đã lưu
def longest(p, t):
    b = c = 0
    for v in p:
        c = c + 1 if v >= t else 0; b = max(b, c)
    return b
def majority(p):
    pos = sum(v >= 0.5 for v in p); neg = len(p) - pos
    return int(pos > neg) if pos != neg else int(sum(p) / len(p) >= 0.5)
kcons = lambda p: int(longest(p, 0.8) >= 5)
runs = {}
for f in glob.glob("outputs/api/*/prediction.json"):
    if dt.datetime.fromtimestamp(os.path.getmtime(f)) <= dt.datetime(2026, 10, 14):
        p = json.load(open(f)).get("clip_probs") or []
        if p: runs[os.path.basename(os.path.dirname(f))] = p
a = {k: majority(p) for k, p in runs.items()}; b = {k: kcons(p) for k, p in runs.items()}
ch = [k for k in runs if a[k] != b[k]]
print(f"\n== CÂU 4: {len(runs)} lượt chạy (file prediction.json đến 13/10/2026)")
print(f"  đa số: {sum(a.values())} lượt bạo lực | k=5, tau=0,8: {sum(b.values())} | đổi nhãn: {len(ch)} "
      f"(0->1: {sum(a[k]==0 for k in ch)}, 1->0: {sum(a[k]==1 for k in ch)})")
mp = {r["ma_mau"]: r for r in csv.DictReader(open("error_analysis/PRIVATE_code_mapping.csv", encoding="utf-8-sig"))}
lab = {r["ma_mau"]: r for r in csv.DictReader(open("error_analysis/error_cases.csv", encoding="utf-8-sig"))}
cm = {"đa số": [0, 0, 0, 0], "k=5": [0, 0, 0, 0]}
for code in sorted(c for c in lab if c.startswith("U")):
    suf = mp[code]["prediction_dir"].split("…")[-1]; k = next(k for k in runs if k.endswith(suf)); p = runs[k]
    y = int(lab[code]["nhan_that"] == "violence")
    for name, pred in (("đa số", majority(p)), ("k=5", kcons(p))):
        cm[name][[3, 2, 1, 0][y * 2 + pred] if False else {(1,1):0,(1,0):1,(0,0):2,(0,1):3}[(y, pred)]] += 1
    print(f"  {code}: nhãn={y} đa số={majority(p)} k=5={kcons(p)} p_max={max(p):.3f} chuỗi dài nhất p>=0,8: {longest(p,0.8)}")
for name, (tp, fn, tn, fp) in cm.items():
    print(f"  {name}: TP={tp} FN={fn} TN={tn} FP={fp}")

# ---- Ý 3(e): khoảng cách giữa các cảnh báo webcam
db = sqlite3.connect("file:../data/history.db?mode=ro", uri=True)
T = [dt.datetime.fromisoformat(r[0]) for r in db.execute(
    "select created_at from detections where source='webcam' and created_at<'2026-10-14' order by created_at, id")]
g = [(y - x).total_seconds() for x, y in zip(T, T[1:])]
within = [v for v in g if v <= 300]
print(f"\n== Ý 3(e): {len(T)} cảnh báo, {len(g)} khoảng trên toàn chuỗi ({sum(v<=10 for v in g)} <= 10 s); "
      f"tách phiên khi cách > 5 phút: {len(g)-len(within)+1} phiên, {len(within)} khoảng trong phiên, {sum(v<=10 for v in within)} <= 10 s")
