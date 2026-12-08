#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
dup_filter.py - หาภาพซ้ำใน dataset YOLO แล้วเก็บไว้ภาพเดียวต่อกลุ่ม

ตรวจ 3 แบบ
  1) EXACT     ไฟล์เหมือนกันทุก byte หรือพิกเซลเหมือนกันทุกจุด (เช่น save ซ้ำคนละชื่อ)
  2) NAME      ชื่อเดียวกันหลังตัด prefix ที่ Label Studio เติมให้ตอน upload
               เช่น 509da5c3-capture_x.png กับ 77ab01ff-capture_x.png  (upload ภาพเดิมซ้ำ)
  3) NEAR      ภาพเกือบเหมือน (กล้องถ่ายซ้ำตอนข้าวยังไม่ขยับ)
               - ลบพื้นหลังลายเส้นที่เหมือนกันทุกภาพออกก่อน แล้วเทียบเฉพาะเมล็ดข้าว
               - ภาพซ้ำ = จุดที่ต่างกันเกิน 20 ระดับสี น้อยกว่า --max-diff (ค่าเริ่มต้น 2%)

ภาพว่าง (ไม่มีเมล็ดข้าว) จะดูเหมือนกันหมดโดยธรรมชาติ -> นับแยกเป็น EMPTY และไม่ถูกคัดออก
(ยกเว้นซ้ำแบบ EXACT/NAME)

ในแต่ละกลุ่มจะเก็บไว้ 1 ภาพ ลำดับความสำคัญ:
  อยู่ใน val_split.txt (กัน validation รั่วไป train)  >  มี label มากกว่า  >  PNG ก่อน JPG  >  ชื่อเรียงก่อน

การใช้งาน (เหมือน blur_filter.py)
  python dup_filter.py                   ดูรายงานอย่างเดียว ไม่ย้ายไฟล์
  python dup_filter.py --move            ย้ายภาพซ้ำ + label ออก
  python dup_filter.py --apply-exclude   ย้ายภาพตามรายชื่อเดิมออก (หลัง export จาก Label Studio ใหม่)

ผลเก็บใน dup_output\
    dup_exclude.txt               รายชื่อภาพซ้ำที่เคยคัดออก (ลบบรรทัดเพื่อเอาภาพกลับ)
    20261207_130000\
      dup_groups.csv              ทุกกลุ่มภาพซ้ำ: KEEP / DUP
      dup_review.html             ดูรูปย่อแต่ละกลุ่มเทียบกัน
      summary.json
      thumbs\
      rejected\images|labels      (เฉพาะตอนใช้ --move)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import html
import json
import os
import re
import shutil
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from urllib.parse import unquote, urlparse

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    import cv2
    import numpy as np
except ImportError:
    print("ต้องติดตั้ง OpenCV ก่อน:  pip install opencv-python numpy", file=sys.stderr)
    raise SystemExit(1)

ROOT = Path(__file__).resolve().parent
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
LS_PREFIX = re.compile(r"^[0-9a-f]{8}-", re.IGNORECASE)
TW, TH = 160, 128  # ขนาดภาพย่อที่ใช้เทียบ


# ---------------------------------------------------------------- per-image features
def edge_points(gray: "np.ndarray") -> int:
    """จำนวนจุดขอบแนวตั้งของเมล็ด (วิธีเดียวกับ blur_filter) - น้อย = ภาพว่าง"""
    g = gray.astype(np.float32)
    g2 = np.abs(cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 2.0), cv2.CV_32F, 0, 1, ksize=3))
    local_max = cv2.dilate(g2, np.ones((5, 1), np.uint8))
    thr = max(float(np.percentile(g2, 97)), 32.0)
    return int(((g2 >= local_max) & (g2 > thr)).sum())


def features(path: Path) -> dict:
    out = {"path": str(path), "ok": False}
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return out
    out["md5"] = hashlib.md5(data.tobytes()).hexdigest()
    color = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if color is None:
        return out
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    out["pix"] = hashlib.md5(gray.tobytes() + str(gray.shape).encode()).hexdigest()
    h, w = gray.shape
    s = min(1.0, 640 / max(h, w))
    g640 = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else gray
    out["edges"] = edge_points(g640)
    t = cv2.resize(cv2.GaussianBlur(g640, (0, 0), 1.5), (TW, TH), interpolation=cv2.INTER_AREA)
    out["thumb"] = t.astype(np.uint8)
    # รูปย่อสี สำหรับหน้า review
    small = cv2.resize(color, (240, round(240 * h / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
    out["jpg"] = buf.tobytes() if ok else b""
    out["ok"] = True
    return out


# ---------------------------------------------------------------- helpers
def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def label_for(img: Path, images_dir: Path, labels_dir: Path) -> Path:
    return labels_dir / img.relative_to(images_dir).with_suffix(".txt")


def count_boxes(lbl: Path) -> int:
    try:
        return sum(1 for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip())
    except OSError:
        return -1


def move_pair(img: Path, images_dir: Path, labels_dir: Path, dest: Path) -> None:
    rel = img.relative_to(images_dir)
    (dest / "images" / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(img), str(dest / "images" / rel))
    lbl = label_for(img, images_dir, labels_dir)
    if lbl.exists():
        (dest / "labels" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(lbl), str(dest / "labels" / rel.with_suffix(".txt")))


def load_list(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")}


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def write_review(path: Path, groups: list[dict], images_dir: Path) -> None:
    blocks = []
    for g in groups:
        cards = []
        for m in g["members"]:
            color = "#27ae60" if m["action"] == "KEEP" else "#c0392b"
            uri = Path(m["path"]).resolve().as_uri()
            lk = (f' <a target="_blank" href="{html.escape(m["task_url"])}">เปิด task {m["task_id"]} &#8599;</a>'
                  if m["task_url"] else " <small>(ไม่พบ task)</small>")
            cards.append(
                f'<div class="card" style="border-color:{color}"><a target="_blank" href="{uri}">'
                f'<img loading="lazy" src="thumbs/{m["thumb"]}"></a><div><b style="color:{color}">'
                f'{m["action"]}</b> {m["note"]}{lk}<br><small>{html.escape(Path(m["path"]).name)}</small>'
                f'</div></div>')
        blocks.append(f'<div class="grp"><h3>กลุ่ม {g["id"]} - {g["kind"]} ({len(g["members"])} ภาพ)'
                      f'</h3><div class="row">{"".join(cards)}</div></div>')
    page = f"""<!doctype html><meta charset="utf-8"><title>Duplicate review</title>
<style>body{{font-family:sans-serif;background:#222;color:#eee;margin:16px}}
.grp{{background:#2b2b2b;border-radius:8px;padding:6px 10px;margin-bottom:12px}} h3{{margin:4px 0 8px;font-size:15px}}
.row{{display:flex;gap:10px;flex-wrap:wrap}}
.card{{width:240px;border:3px solid;border-radius:6px;background:#333;color:#eee;font-size:12px}} .card a{{color:#7fb8ff}}
.card img{{width:100%;display:block}} .card div{{padding:4px 6px;word-break:break-all}}</style>
<h2>Duplicate review - {html.escape(str(images_dir))}</h2>
<p>{len(groups)} กลุ่ม. เขียว = แนะนำให้เก็บ, แดง = ภาพซ้ำที่ควรลบใน Label Studio (คลิก "เปิด task"). คลิกรูปเพื่อดูภาพเต็ม</p>
{''.join(blocks) or '<p>ไม่พบภาพซ้ำ</p>'}"""
    path.write_text(page, encoding="utf-8")


# ---------------------------------------------------------------- Label Studio task links
LS_PREFIX_RE = re.compile(r"^[0-9a-f]{8}-", re.IGNORECASE)


def find_tasks_json(images_dir: Path, given: "Path | None") -> "Path | None":
    """JSON ที่ใช้หา task ID: ที่ระบุเอง > JSON ล่าสุดใน custom_data (export รอบนี้) > project-9.json"""
    if given:
        return given if given.is_file() else None
    cands = sorted(images_dir.parent.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    if cands:
        return cands[0]
    fallback = ROOT / "project-9.json"
    return fallback if fallback.is_file() else None


def load_task_map(json_path: "Path | None") -> tuple[dict, dict]:
    """คืน (ชื่อไฟล์เต็ม -> task id, ชื่อที่ตัด prefix แล้ว -> {task id})"""
    full, stripped = {}, {}
    if not json_path:
        return full, stripped
    try:
        obj = json.loads(json_path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return full, stripped
    if isinstance(obj, dict):
        obj = obj.get("tasks", obj.get("results", []))
    for t in obj if isinstance(obj, list) else []:
        if not isinstance(t, dict) or "id" not in t:
            continue
        for val in (t.get("data") or {}).values():
            if not isinstance(val, str):
                continue
            name = Path(unquote(urlparse(val).path.replace("\\", "/"))).name.lower()
            if Path(name).suffix not in IMG_EXT:
                continue
            full[name] = str(t["id"])
            stripped.setdefault(LS_PREFIX_RE.sub("", name), set()).add(str(t["id"]))
    return full, stripped


def task_id_for(path: str, task_map: tuple[dict, dict]) -> str:
    full, stripped = task_map
    name = Path(path).name.lower()
    if name in full:
        return full[name]
    if LS_PREFIX_RE.match(name):
        return ""  # ชื่อมี prefix ของ Label Studio แต่ไม่มีใน JSON -> อย่าเดา (อาจเป็น task อื่น)
    ids = stripped.get(LS_PREFIX_RE.sub("", name), set())
    return next(iter(ids)) if len(ids) == 1 else ""


def task_url(tid: str, base_url: str, project_id: int) -> str:
    return f"{base_url.rstrip('/')}/projects/{project_id}/data?task={tid}" if tid else ""


# ---------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description="หาภาพซ้ำใน dataset YOLO")
    ap.add_argument("--images", type=Path, default=ROOT / "custom_data" / "images")
    ap.add_argument("--labels", type=Path, default=None, help="ค่าเริ่มต้น: โฟลเดอร์ labels ข้างๆ images")
    ap.add_argument("--max-diff", type=float, default=0.02,
                    help="ภาพเกือบซ้ำ = สัดส่วนพิกเซลที่ต่างกัน < ค่านี้ (ค่าเริ่มต้น 0.02 = 2%%)")
    ap.add_argument("--no-near", action="store_true", help="ตรวจแค่ EXACT/NAME ไม่ตรวจภาพเกือบซ้ำ")
    ap.add_argument("--val-split", type=Path, default=ROOT / "val_split.txt")
    ap.add_argument("--out", type=Path, default=ROOT / "dup_output")
    ap.add_argument("--exclude-file", type=Path, default=None,
                    help="ค่าเริ่มต้น: dup_output\\dup_exclude.txt")
    ap.add_argument("--move", action="store_true", help="ย้ายภาพซ้ำ + label ออก")
    ap.add_argument("--apply-exclude", action="store_true", help="ย้ายภาพตาม dup_exclude.txt ออก")
    ap.add_argument("--tasks-json", type=Path, default=None,
                    help="Label Studio JSON สำหรับลิงก์ไป task (ค่าเริ่มต้น: JSON ล่าสุดใน custom_data หรือ project-9.json)")
    ap.add_argument("--base-url", default="http://pc-max:8080", help="address ของ Label Studio")
    ap.add_argument("--project-id", type=int, default=9)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    a = ap.parse_args()

    images_dir = a.images.resolve()
    labels_dir = (a.labels or images_dir.parent / "labels").resolve()
    if not images_dir.is_dir():
        print(f"ไม่พบโฟลเดอร์ภาพ: {images_dir}", file=sys.stderr)
        return 2
    images = list_images(images_dir)
    if not images:
        print(f"ไม่พบภาพใน {images_dir}")
        return 0
    out_root = a.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    exclude_file = a.exclude_file or out_root / "dup_exclude.txt"
    exclude = load_list(exclude_file)
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")

    if a.apply_exclude:
        targets = [p for p in images if p.name in exclude]
        dest = out_root / f"exclude_{stamp}" / "rejected"
        for p in targets:
            move_pair(p, images_dir, labels_dir, dest)
        print(f"dup_exclude.txt มี {len(exclude)} ชื่อ -> ย้ายออก {len(targets)} ภาพ"
              + (f" ไปที่ {dest}" if targets else ""))
        return 0

    run_dir = out_root / stamp
    thumb_dir = run_dir / "thumbs"
    thumb_dir.mkdir(parents=True, exist_ok=True)

    print(f"กำลังอ่าน {len(images)} ภาพ ({a.workers} processes) ...")
    feats = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, f in enumerate(ex.map(features, images, chunksize=8), 1):
            feats.append(f)
            if i % 500 == 0 or i == len(images):
                print(f"  {i}/{len(images)}", flush=True)

    ok = [f for f in feats if f["ok"]]
    bad = [f for f in feats if not f["ok"]]
    n = len(ok)
    uf = UnionFind(n)
    kind = defaultdict(set)  # pair -> reasons

    def link(i: int, j: int, why: str) -> None:
        uf.union(i, j)
        kind[(min(i, j), max(i, j))].add(why)

    # 1) EXACT
    for key in ("md5", "pix"):
        seen: dict[str, int] = {}
        for i, f in enumerate(ok):
            if f[key] in seen:
                link(seen[f[key]], i, "EXACT")
            else:
                seen[f[key]] = i
    # 2) NAME (ตัด prefix ของ Label Studio)
    seen = {}
    for i, f in enumerate(ok):
        base = LS_PREFIX.sub("", Path(f["path"]).name).lower()
        if base in seen:
            link(seen[base], i, "NAME")
        else:
            seen[base] = i

    # 3) NEAR - เทียบเฉพาะส่วนที่ต่างจากพื้นหลัง
    empty = np.array([f["edges"] < 300 for f in ok])
    near_pairs = 0
    if not a.no_near and n > 1:
        T = np.stack([f["thumb"] for f in ok]).astype(np.float32)
        T = T - T.mean(axis=(1, 2), keepdims=True) + 128.0  # ชดเชยความสว่างต่างกัน
        bg = np.median(T[empty] if empty.sum() >= 20 else T, axis=0)
        idx = np.where(~empty)[0]
        if len(idx) > 1:
            R = T[idx] - bg
            Rs = np.stack([cv2.resize(r, (TW // 2, TH // 2), interpolation=cv2.INTER_AREA).ravel() for r in R])
            Rs = (Rs - Rs.mean(1, keepdims=True)) / (Rs.std(1, keepdims=True) + 1e-6)
            Rs /= np.sqrt(Rs.shape[1])
            chunk = 1024
            for s0 in range(0, len(idx), chunk):
                C = Rs[s0:s0 + chunk] @ Rs.T  # correlation ของส่วนที่เป็นเมล็ด
                ii, jj = np.where(C > 0.8)    # ผู้สมัคร แล้วค่อยยืนยันด้วย diff
                for a_, b_ in zip(ii + s0, jj):
                    if a_ >= b_:
                        continue
                    ia, ib = idx[a_], idx[b_]
                    frac = float((np.abs(T[ia] - T[ib]) > 20).mean())
                    if frac < a.max_diff:
                        link(int(ia), int(ib), f"NEAR")
                        near_pairs += 1

    # ---- สร้างกลุ่ม
    members = defaultdict(list)
    for i in range(n):
        members[uf.find(i)].append(i)
    val_stems = load_list(a.val_split)
    tj = find_tasks_json(images_dir, a.tasks_json)
    tmap = load_task_map(tj)
    groups = []
    for root, mem in members.items():
        if len(mem) < 2:
            continue
        reasons = set()
        for x in mem:
            for y in mem:
                if x < y:
                    reasons |= kind.get((x, y), set())
        info = []
        for i in mem:
            p = Path(ok[i]["path"])
            boxes = count_boxes(label_for(p, images_dir, labels_dir))
            in_val = p.stem in val_stems
            lossy = p.suffix.lower() in {".jpg", ".jpeg", ".webp"}  # ชอบเก็บต้นฉบับ PNG/BMP มากกว่า
            info.append((not in_val, -boxes, lossy, p.name, i, boxes, in_val))
        info.sort()
        gid = len(groups) + 1
        ms = []
        for rank, (_, _, _, _, i, boxes, in_val) in enumerate(info):
            note = ("val " if in_val else "") + (f"{boxes} box" if boxes >= 0 else "no label")
            tid = task_id_for(ok[i]["path"], tmap)
            ms.append({"i": i, "path": ok[i]["path"], "action": "KEEP" if rank == 0 else "DUP",
                       "task_id": tid, "task_url": task_url(tid, a.base_url, a.project_id),
                       "boxes": boxes, "in_val": in_val, "note": note, "thumb": f"{gid:05d}_{rank}.jpg"})
            (thumb_dir / f"{gid:05d}_{rank}.jpg").write_bytes(ok[i]["jpg"])
        groups.append({"id": gid, "kind": "+".join(sorted(reasons)), "members": ms})

    dups = [m for g in groups for m in g["members"] if m["action"] == "DUP"]
    split_groups = sum(1 for g in groups
                       if any(m["in_val"] for m in g["members"]) and not all(m["in_val"] for m in g["members"]))

    with (run_dir / "dup_groups.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["group", "kind", "action", "boxes", "in_val", "task_id", "task_url", "path"])
        for g in groups:
            for m in g["members"]:
                w.writerow([g["id"], g["kind"], m["action"], m["boxes"], m["in_val"],
                            m["task_id"], m["task_url"], m["path"]])
        for f in bad:
            w.writerow(["", "READ_ERROR", "", "", "", "", "", f["path"]])
    (run_dir / "dup_tasks.txt").write_text(
        "".join(f'{m["task_id"] or "-"}\tกลุ่ม {g["id"]}\t{m["task_url"] or Path(m["path"]).name}\n'
                for g in groups for m in g["members"] if m["action"] == "DUP"), encoding="utf-8")
    write_review(run_dir / "dup_review.html", groups, images_dir)

    by_kind = defaultdict(int)
    for g in groups:
        by_kind[g["kind"]] += 1
    summary = {"time": stamp, "images_dir": str(images_dir), "total": len(feats), "read_error": len(bad),
               "empty_frames": int(empty.sum()), "groups": len(groups), "groups_by_kind": dict(by_kind),
               "duplicates_to_remove": len(dups), "groups_split_train_val": split_groups,
               "max_diff": a.max_diff, "moved": bool(a.move), "tasks_json": str(tj) if tj else None,
               "dup_with_task_id": sum(1 for m in dups if m["task_id"])}
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nทั้งหมด {len(feats)} ภาพ | กลุ่มภาพซ้ำ {len(groups)} กลุ่ม {dict(by_kind) if by_kind else ''}")
    print(f"ภาพซ้ำที่จะคัดออก {len(dups)} ภาพ (เก็บไว้กลุ่มละ 1)")
    if split_groups:
        print(f"  ! {split_groups} กลุ่มมีภาพอยู่ทั้งใน validation และ train (ข้อมูล val รั่ว) - จะเก็บภาพใน val ไว้")
    print(f"ภาพว่าง (ไม่มีเมล็ด) {int(empty.sum())} ภาพ - ไม่นับเป็นภาพซ้ำ"
          + (f" | อ่านไม่ได้ {len(bad)}" if bad else ""))
    print(f"ผลรอบนี้: {run_dir}\n  dup_groups.csv  dup_review.html  dup_tasks.txt  summary.json  thumbs\\")
    if tj:
        print(f"ลิงก์ Label Studio จาก {tj.name}: ภาพซ้ำหา task เจอ "
              f"{sum(1 for m in dups if m['task_id'])}/{len(dups)}")
    else:
        print("! ไม่พบ Label Studio JSON - รายงานจะไม่มีลิงก์ไป task (ใส่ --tasks-json)")

    if not a.move:
        print("\nเปิด dup_review.html แล้วคลิก 'เปิด task' ของภาพสีแดง เพื่อลบใน Label Studio")
        return 0
    dest = run_dir / "rejected"
    for m in dups:
        p = Path(m["path"])
        move_pair(p, images_dir, labels_dir, dest)
        exclude.add(p.name)
    exclude_file.write_text("# ภาพซ้ำที่ถูกคัดออก (ชื่อไฟล์รวมนามสกุล) - ลบบรรทัดออกเพื่อเอาภาพกลับมาใช้\n"
                            + "\n".join(sorted(exclude)) + "\n", encoding="utf-8")
    print(f"\nย้ายแล้ว {len(dups)} ภาพ -> {dest}\nบันทึกชื่อใน {exclude_file} (ทั้งหมด {len(exclude)} ชื่อ)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
