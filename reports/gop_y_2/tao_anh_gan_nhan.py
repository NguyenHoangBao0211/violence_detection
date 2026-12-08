"""Chọn video cho góp ý 2 và tạo dải ảnh có ghi giây để gán nhãn nhanh."""
import csv, json, os, sys, math
import cv2, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gop_y_2_tu_lich_su as G
ROOT = G.ROOT
runs = G.load_runs()
sel = []
for v, r in runs.items():
    p = json.load(open(r["pred_json"], encoding="utf-8"))["clip_probs"]
    preds = [fn(p) for fn, _, _ in G.RULES.values()]
    if len(set(preds)) > 1 or r["dur"] >= 20: sel.append(r)
sel.sort(key=lambda r: r["created_at"])
def local(p): return os.path.join(ROOT, p.split("violence-detection\\violence-detection\\")[-1].replace("\\", "/"))
with open("danh_sach_video.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f); w.writerow(["stt", "video", "ma_lich_su", "thoi_luong_s", "anh_gan_nhan", "video_xem_lai"])
    for i, r in enumerate(sel, 1): w.writerow([i, r["file"], r["hid"], f"{r['dur']:.1f}", f"anh_gan_nhan/{i:02d}_*.jpg", r["video_path"]])
for who in ("A", "B"):
    with open(f"nhan_nguoi_{who}.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f); w.writerow(["video", "start_s", "end_s", "ghi_chu"])
        for r in sel: w.writerow([r["file"], "", "", ""])
TW, PER = 220, 40
for i, r in enumerate(sel, 1):
    cap = cv2.VideoCapture(local(r["video_path"])); fps = cap.get(cv2.CAP_PROP_FPS) or 30
    dur_est = r["dur"]; step = 0.5 if dur_est <= 60 else 1.0
    thumbs, idx, nxt = [], 0, 0.0
    while True:
        ok, fr = cap.read()
        if not ok: break
        t_now = idx / fps; idx += 1
        if t_now + 1e-6 < nxt: continue
        h, w0 = fr.shape[:2]; th = cv2.resize(fr, (TW, int(TW * h / w0)))
        cv2.rectangle(th, (0, 0), (TW, 26), (0, 0, 0), -1)
        cv2.putText(th, f"{nxt:.1f} s", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        thumbs.append(th); nxt += step
    if not thumbs: print("không đọc được", r["file"]); continue
    dur = idx / fps
    hmax = max(t.shape[0] for t in thumbs)
    thumbs = [cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(40, 40, 40)) for t in thumbs]
    pages = math.ceil(len(thumbs) / PER); base = os.path.splitext(r["file"])[0][:30]
    for pg in range(pages):
        chunk = thumbs[pg * PER:(pg + 1) * PER]; cols = 8
        while len(chunk) % cols: chunk.append(np.full_like(thumbs[0], 40))
        grid = np.vstack([np.hstack(chunk[k:k + cols]) for k in range(0, len(chunk), cols)])
        title = np.full((40, grid.shape[1], 3), 255, np.uint8)
        cv2.putText(title, f"{i:02d}. {r['file']}  ({dur:.1f} s)  trang {pg + 1}/{pages}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        cv2.imwrite(f"anh_gan_nhan/{i:02d}_{base}_p{pg + 1}.jpg", np.vstack([title, grid]), [cv2.IMWRITE_JPEG_QUALITY, 80])
    print(f"{i:02d} {r['file']} {dur:.1f}s {pages} trang")
print("Đã chọn", len(sel), "video")
