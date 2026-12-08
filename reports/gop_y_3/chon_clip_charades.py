"""Góp ý 3 bằng bộ Charades: chọn các clip sinh hoạt trong nhà KHÔNG có hành động mạnh,
đủ khoảng 60 phút, rồi chấm bằng đúng logic trang Camera (src/research/false_alarms.py).

Chuẩn bị (tải tay từ trang Charades của Allen Institute for AI, giấy phép nghiên cứu phi thương mại):
  - Charades.zip (chú thích): cần Charades_v1_test.csv và Charades_v1_classes.txt
  - Charades_v1_480.zip (video 480p)
Giải nén vào data/charades/ (ví dụ data/charades/Charades/..., data/charades/Charades_v1_480/*.mp4)

Chạy trong thư mục gốc dự án:
  python reports/gop_y_3/chon_clip_charades.py --root data/charades --phut 60
Script chép clip đã chọn vào data/charades_calm/ và ghi reports/gop_y_3/danh_sach_charades.csv.
Sau đó chấm (PowerShell, cần GPU):
  python -m src.research.false_alarms replay (Get-ChildItem data\\charades_calm\\*.mp4).FullName --out reports\\gop_y_3\\charades
"""
import argparse, csv, random, re, shutil
from pathlib import Path

import cv2

# Loại mọi clip có hành động mạnh hoặc dễ nhầm với bạo lực
LOAI = re.compile(r"throw|toss|run|jump|fight|punch|hit|kick|push|wrestl|swing|smash|slam|danc|tickl|grab", re.I)


def tim(root: Path, name: str) -> Path:
    hits = list(root.rglob(name))
    if not hits:
        raise SystemExit(f"Không tìm thấy {name} trong {root}")
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/charades")
    ap.add_argument("--phut", type=float, default=60)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--out", default="data/charades_calm")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    root = Path(a.root)
    classes = {}
    for ln in tim(root, "Charades_v1_classes.txt").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            cid, name = ln.split(" ", 1)
            classes[cid] = name.strip()
    bad = {c for c, n in classes.items() if LOAI.search(n)}
    rows = list(csv.DictReader(open(tim(root, f"Charades_v1_{a.split}.csv"), encoding="utf-8")))
    vids = {p.stem: p for p in root.rglob("*.mp4")}
    ok = []
    for r in rows:
        acts = [x.split()[0] for x in r["actions"].split(";") if x.strip()]
        if r.get("verified", "").lower() != "yes" or not acts or any(c in bad for c in acts) or r["id"] not in vids:
            continue
        ok.append((r, acts))
    random.Random(a.seed).shuffle(ok)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    chosen, total = [], 0.0
    for r, acts in ok:
        if total >= a.phut * 60:
            break
        src = vids[r["id"]]
        cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or 30; n = cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
        dur = n / fps if fps else 0
        if dur < 5:
            continue
        shutil.copy2(src, out / src.name)
        chosen.append({"id": r["id"], "scene": r["scene"], "duration_s": round(dur, 2),
                       "actions": "; ".join(classes[c] for c in acts)})
        total += dur
    with open("reports/gop_y_3/danh_sach_charades.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["id", "scene", "duration_s", "actions"]); w.writeheader(); w.writerows(chosen)
    print(f"Lớp bị loại ({len(bad)}): " + ", ".join(sorted(classes[c] for c in bad)))
    print(f"Hợp lệ: {len(ok)} clip; đã chọn {len(chosen)} clip, tổng {total/60:.1f} phút -> {out}")


if __name__ == "__main__":
    main()
