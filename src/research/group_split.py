"""Split field recordings so the test set shares no session, person or place
with the data used for training and model selection.

Input: a CSV with one row per clip or long video
    path,label,session_id,persons,location[,camera]
`persons` lists everyone visible, separated by ';' (codes such as P01, not
names). Paths are relative to the CSV's folder or absolute.

Rule. Test locations and test persons are held out together:
  test  = sessions recorded at a test location with only test persons in view
  pool  = sessions with no test location and no test person (train/val, split
          by session)
  excluded = the rest (a test person at a training location, or the reverse);
          they would leak, so no split uses them.
People and places that the deployed models already saw (the team in MyWebcam,
the room it was filmed in) go in --seen-persons / --seen-locations and are
never put in test.

  python -m src.research.group_split data/field/clips.csv --test-locations L3,L4 \
      --seen-persons P01,P02 --seen-locations L1
  python -m src.research.group_split data/field/clips.csv --auto 0.3 --seen-persons P01,P02
  python -m src.research.group_split --check data/field/split.csv --against train_manifest.csv

Writes <csv folder>/split.csv (the input plus `split`, `group_id`, `sha256`)
and split_report.json. Re-running with the same arguments gives the same split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.research.provenance import sha256

REQUIRED = {"path", "label", "session_id", "persons", "location"}


def _set(cell) -> set[str]:
    return {p.strip() for p in str(cell).split(";") if p.strip() and str(cell) != "nan"}


def _csv_list(text: str | None) -> set[str]:
    return {t.strip() for t in (text or "").split(",") if t.strip()}


def load(csv: Path) -> pd.DataFrame:
    df = pd.read_csv(csv, dtype=str)
    missing = REQUIRED - set(df.columns)
    if missing:
        raise SystemExit(f"Thiếu cột {sorted(missing)} trong {csv}")
    df["label"] = df.label.astype(int)
    if not set(df.label) <= {0, 1}:
        raise SystemExit("label phải là 0 (không bạo lực) hoặc 1 (bạo lực)")
    df["resolved"] = [str(p if Path(p).is_absolute() else (csv.parent / p)) for p in df.path]
    gone = [p for p in df.resolved if not Path(p).is_file()]
    if gone:
        raise SystemExit(f"{len(gone)} tệp không tồn tại, ví dụ {gone[:3]}")
    # A session has one place and one cast; anything else is a labelling error.
    for col in ("location",):
        bad = df.groupby("session_id")[col].nunique()
        if (bad > 1).any():
            raise SystemExit(f"Phiên có nhiều {col}: {list(bad[bad > 1].index)[:5]}")
    return df


def session_table(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in df.groupby("session_id"):
        persons = set().union(*(_set(p) for p in g.persons))
        rows.append({"session_id": sid, "location": g.location.iloc[0], "persons": persons,
                     "n": len(g), "n_violent": int(g.label.sum())})
    return pd.DataFrame(rows)


def pick_auto(sessions: pd.DataFrame, frac: float, seed: int, seen_p: set, seen_l: set) -> tuple[set, set]:
    """Add whole locations to test, in a seeded order, until `frac` of the clips."""
    locations = sorted(set(sessions.location) - seen_l)
    np.random.default_rng(seed).shuffle(locations)
    test_l, test_p = set(), set()
    total = sessions.n.sum()
    for loc in locations:
        if sessions[sessions.location.isin(test_l)].n.sum() >= frac * total:
            break
        test_l.add(loc)
        for persons in sessions[sessions.location == loc].persons:
            test_p |= persons - seen_p
    return test_l, test_p


def assign(sessions: pd.DataFrame, test_l: set, test_p: set, val_frac: float, seed: int) -> dict[str, str]:
    out = {}
    for s in sessions.itertuples():
        at_test_place = s.location in test_l
        has_test_person = bool(s.persons & test_p)
        if at_test_place and s.persons <= test_p:
            out[s.session_id] = "test"
        elif not at_test_place and not has_test_person:
            # Stable per session, independent of which other sessions exist.
            h = int(hashlib.md5(f"{seed}/{s.session_id}".encode()).hexdigest(), 16) % 1000
            out[s.session_id] = "val" if h < val_frac * 1000 else "train"
        else:
            out[s.session_id] = "excluded"
    return out


def check(df: pd.DataFrame, against: pd.DataFrame | None = None) -> list[str]:
    """Problems that would make the test set not independent; [] if none."""
    problems = []
    used = df[df.split.isin(["train", "val"])]
    test = df[df.split == "test"]
    for col, label in (("session_id", "phiên"), ("location", "địa điểm")):
        both = set(used[col]) & set(test[col])
        if both:
            problems.append(f"{label} vừa ở train/val vừa ở test: {sorted(both)[:5]}")
    persons_used = set().union(*map(_set, used.persons)) if len(used) else set()
    persons_test = set().union(*map(_set, test.persons)) if len(test) else set()
    if persons_used & persons_test:
        problems.append(f"người vừa ở train/val vừa ở test: {sorted(persons_used & persons_test)[:5]}")
    if "sha256" in df.columns:
        dup = df[df.split != "excluded"].groupby("sha256").split.nunique()
        if (dup > 1).any():
            problems.append(f"{int((dup > 1).sum())} tệp trùng nội dung nằm ở nhiều tập")
        if against is not None and "sha256" in against.columns:
            seen = set(against.sha256) & set(test.sha256)
            if seen:
                problems.append(f"{len(seen)} tệp test trùng từng byte với manifest huấn luyện")
    for split in ("test",):
        labels = set(df[df.split == split].label)
        if labels and labels != {0, 1}:
            problems.append(f"tập {split} chỉ có một lớp: {labels}")
    return problems


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Chia dữ liệu thực địa theo phiên, người và địa điểm")
    ap.add_argument("csv", nargs="?", help="CSV: path,label,session_id,persons,location")
    ap.add_argument("--test-locations", help="địa điểm dành cho test, cách nhau bởi dấu phẩy")
    ap.add_argument("--test-persons", help="người dành cho test (mặc định: mọi người ở địa điểm test, trừ --seen-persons)")
    ap.add_argument("--auto", type=float, help="tự chọn địa điểm test đến khi đạt tỷ lệ clip này, ví dụ 0.3")
    ap.add_argument("--seen-persons", help="người đã có trong dữ liệu huấn luyện (không được vào test)")
    ap.add_argument("--seen-locations", help="địa điểm đã có trong dữ liệu huấn luyện")
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--check", help="chỉ kiểm tra một split.csv đã có")
    ap.add_argument("--against", help="manifest huấn luyện có cột sha256, để tìm tệp test trùng")
    args = ap.parse_args()
    against = pd.read_csv(args.against, dtype=str) if args.against else None

    if args.check:
        df = pd.read_csv(args.check, dtype=str)
        df["label"] = df.label.astype(int)
        problems = check(df, against)
        print("\n".join(f"LỖI: {p}" for p in problems) or "OK: test độc lập theo phiên, người và địa điểm.")
        raise SystemExit(1 if problems else 0)
    if not args.csv:
        ap.error("cần CSV đầu vào hoặc --check")

    csv = Path(args.csv)
    df = load(csv)
    sessions = session_table(df)
    seen_p, seen_l = _csv_list(args.seen_persons), _csv_list(args.seen_locations)
    if args.auto:
        test_l, test_p = pick_auto(sessions, args.auto, args.seed, seen_p, seen_l)
    else:
        test_l = _csv_list(args.test_locations)
        if not test_l:
            ap.error("cần --test-locations hoặc --auto")
        test_p = _csv_list(args.test_persons) or set().union(
            *sessions[sessions.location.isin(test_l)].persons) - seen_p
    if test_l & seen_l or test_p & seen_p:
        raise SystemExit("Người/địa điểm đã thấy khi huấn luyện không được dùng làm test.")

    split_of = assign(sessions, test_l, test_p, args.val_frac, args.seed)
    df["split"] = df.session_id.map(split_of)
    df["group_id"] = "session/" + df.session_id
    print("Đang băm SHA-256...")
    df["sha256"] = [sha256(p) for p in df.resolved]
    problems = check(df, against)

    summary = df.groupby(["split", "label"]).size().unstack(fill_value=0)
    report = {
        "test_locations": sorted(test_l), "test_persons": sorted(test_p),
        "seen_persons": sorted(seen_p), "seen_locations": sorted(seen_l),
        "sessions": {k: int(v) for k, v in pd.Series(split_of).value_counts().items()},
        "clips": {s: {str(k): int(v) for k, v in row.items()} for s, row in summary.iterrows()},
        "seed": args.seed, "val_frac": args.val_frac, "problems": problems,
    }
    out = csv.parent / "split.csv"
    df.drop(columns=["resolved"]).to_csv(out, index=False)
    (csv.parent / "split_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(summary.to_string())
    print(f"Địa điểm test: {sorted(test_l)}; người test: {sorted(test_p)}")
    excluded = report["sessions"].get("excluded", 0)
    if excluded:
        print(f"{excluded} phiên bị loại vì trộn người/địa điểm của test và train.")
    for p in problems:
        print("LỖI:", p)
    print(f"saved: {out}")
    raise SystemExit(1 if problems else 0)


if __name__ == "__main__":
    main()
