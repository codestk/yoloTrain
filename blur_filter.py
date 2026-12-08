#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
blur_filter.py - ตรวจความคมชัดของภาพใน dataset YOLO และคัดภาพเบลอออก

วิธีวัด (ประมาณ "ความกว้างของขอบเบลอ" เป็นพิกเซล = blur_px)
  - ย่อภาพให้ด้านยาวเท่ากับ --size (ค่าเริ่มต้น 640 = ขนาดที่โมเดลเห็นตอนเทรน)
  - หาขอบของเมล็ดข้าวจาก gradient แนวตั้ง (d/dy) -> ลายเส้นแนวตั้งของพื้นหลังไม่ถูกนับ
  - เทียบความชันของขอบที่ 2 สเกล (Gaussian sigma 1 และ 2) แล้วคำนวณย้อนกลับว่า
    ขอบถูกเบลอไปกี่พิกเซล  -> ไม่ขึ้นกับจำนวนเมล็ดในภาพ
  - blur_px สูง = เบลอ   (ภาพคมปกติ ~1.0-1.2,  เบลอชัดเจน >= 1.6,  เบลอหนัก > 2)
  - ภาพที่ไม่มีขอบเลย (ภาพว่างไม่มีข้าว) จะได้สถานะ NO_EDGES และไม่ถูกคัดออก

โหมดการใช้งาน
  1) ดูรายงานก่อน (ไม่ย้ายไฟล์):
       python blur_filter.py
  2) ย้ายภาพเบลอ + label ออกจาก dataset:
       python blur_filter.py --move
  3) ใช้รายชื่อเดิมคัดออกซ้ำ (หลัง export จาก Label Studio ใหม่ทุกครั้ง):
       python blur_filter.py --apply-exclude

ผลทั้งหมดเก็บใน blur_output\ (ไม่รก root):
  blur_output\
    blur_exclude.txt            รายชื่อภาพที่เคยคัดออก (ใช้ข้ามรอบ, ลบบรรทัดเพื่อเอาภาพกลับ)
    20261207_113000\            1 โฟลเดอร์ต่อการรัน 1 ครั้ง
      blur_report.csv           คะแนนทุกภาพ เรียงจากเบลอมากสุด
      blur_review.html          หน้าดูรูปย่อ แบ่งหน้า
      summary.json              สรุปจำนวน
      thumbs\                   รูปย่อสำหรับหน้า review
      rejected\images|labels    ภาพ+label ที่ถูกย้ายออก (เฉพาะตอนใช้ --move)
    exclude_20261208_090000\rejected\...   ภาพที่ย้ายออกด้วย --apply-exclude

เกณฑ์ตัดสิน
  --max-blur 1.6     (ค่าเริ่มต้น) blur_px มากกว่า 1.6 = เบลอ
                     ปรับลดเป็น 1.4 ถ้าอยากคัดเข้มขึ้น / เพิ่มเป็น 2.0 ถ้าอยากเอาออกเฉพาะที่เบลอหนัก
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import html
import json
import os
import re
import shutil
import sys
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


# ---------------------------------------------------------------- scoring
def read_gray(path: Path) -> "np.ndarray | None":
    """อ่านภาพแบบ grayscale (รองรับ path ภาษาไทยบน Windows)"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)


S1, S2 = 1.0, 2.0  # Gaussian sigma ของ 2 สเกลที่ใช้เทียบ


def blur_px(gray: "np.ndarray", min_edges: int = 300) -> tuple[float | None, int]:
    """ประมาณ sigma ของการเบลอที่ขอบเมล็ด (หน่วยพิกเซล) -> (blur_px หรือ None, จำนวนจุดขอบ)"""
    g = gray.astype(np.float32)
    g1 = np.abs(cv2.Sobel(cv2.GaussianBlur(g, (0, 0), S1), cv2.CV_32F, 0, 1, ksize=3))
    g2 = np.abs(cv2.Sobel(cv2.GaussianBlur(g, (0, 0), S2), cv2.CV_32F, 0, 1, ksize=3))
    # จุดขอบ = จุดสูงสุดเฉพาะที่ตามแนวตั้ง และแรงพอ (ตัด noise / พื้นหลังเรียบ)
    local_max = cv2.dilate(g2, np.ones((5, 1), np.uint8))
    thr = max(float(np.percentile(g2, 97)), 32.0)
    mask = (g2 >= local_max) & (g2 > thr)
    n = int(mask.sum())
    if n < min_edges:
        return None, n
    # ขอบแบบ step ที่ถูกเบลอ sigma_b:  g1/g2 = sqrt(sb^2 + S2^2) / sqrt(sb^2 + S1^2)
    r = max(float(np.median(g1[mask] / g2[mask])), 1.0001)
    sb2 = (S2 ** 2 - r ** 2 * S1 ** 2) / (r ** 2 - 1)
    return float(np.sqrt(max(sb2, 0.0))), n


def sharpness(path: Path, size: int, thumb_dir: "Path | None" = None,
              thumb_name: str = "") -> tuple[str, float | None, int, bool]:
    """คืนค่า (path, blur_px, จำนวนจุดขอบ, อ่านไฟล์ได้ไหม)"""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
        color = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    except OSError:
        color = None
    if color is None:
        return str(path), None, 0, False
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if thumb_dir is not None:
        # รูปย่อ JPEG เล็กๆ สำหรับหน้า review (ภาพเต็ม 2-3 MB ต่อภาพทำให้ browser ค้าง)
        # ครอปกลางภาพ 50% เพื่อให้เห็นความเบลอชัด แล้วย่อเหลือกว้าง 320px
        crop = color[h // 4: h * 3 // 4, w // 4: w * 3 // 4]
        tw = 320
        th = max(1, round(crop.shape[0] * tw / crop.shape[1]))
        thumb = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", thumb, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            buf.tofile(str(thumb_dir / thumb_name))
    scale = size / max(h, w)
    if scale < 1:
        gray = cv2.resize(gray, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    b, n = blur_px(gray)
    return str(path), b, n, True


def _score_one(args):
    return sharpness(*args)


# ---------------------------------------------------------------- helpers
def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMG_EXT)


def label_for(img: Path, images_dir: Path, labels_dir: Path) -> Path:
    rel = img.relative_to(images_dir).with_suffix(".txt")
    return labels_dir / rel


def move_pair(img: Path, images_dir: Path, labels_dir: Path, dest: Path) -> bool:
    """ย้ายภาพและ label คู่กันไปยัง dest/images และ dest/labels"""
    rel = img.relative_to(images_dir)
    (dest / "images" / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(img), str(dest / "images" / rel))
    lbl = label_for(img, images_dir, labels_dir)
    if lbl.exists():
        (dest / "labels" / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(lbl), str(dest / "labels" / rel.with_suffix(".txt")))
        return True
    return False


def load_exclude(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {ln.strip() for ln in path.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.startswith("#")}


def save_exclude(path: Path, names: set[str]) -> None:
    lines = ["# ภาพที่ถูกคัดออกเพราะเบลอ (ชื่อไฟล์ไม่รวมนามสกุล) - ลบบรรทัดออกเพื่อเอาภาพกลับมาใช้"]
    path.write_text("\n".join(lines + sorted(names)) + "\n", encoding="utf-8")


def write_review_html(path: Path, rows: list[dict], images_dir: Path, limit: int,
                      thumb_dir: Path, per_page: int = 60) -> None:
    """หน้า HTML แสดงรูปย่อเรียงจากเบลอสุด แบ่งหน้า (โหลดทีละ per_page รูป) - ไม่ทำให้ browser ค้าง"""
    items = []
    for r in rows[:limit]:
        items.append({
            "t": (thumb_dir.name + "/" + r["thumb"]),
            "u": Path(r["path"]).resolve().as_uri(),
            "n": Path(r["path"]).name,
            "s": r["status"],
            "b": round(r["blur"], 2),
            "k": r.get("task_url", ""),
            "i": r.get("task_id", ""),
        })
    data = json.dumps(items, ensure_ascii=False)
    page = f"""<!doctype html><meta charset="utf-8"><title>Blur review</title>
<style>body{{font-family:sans-serif;background:#222;color:#eee;margin:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px}}
.card{{border:3px solid;border-radius:6px;background:#333;color:#eee;font-size:13px}}
.card img{{width:100%;display:block;aspect-ratio:5/4;object-fit:cover;background:#111}}
.card a{{color:#7fb8ff}}
.card div{{padding:4px 6px;word-break:break-all}}
.nav{{margin:10px 0;display:flex;gap:8px;align-items:center}} button{{padding:6px 14px;font-size:14px}}</style>
<h2>Blur review - {html.escape(str(images_dir))}</h2>
<p>เรียงจากเบลอมากสุด {len(items)} ภาพ (รูปย่อ = กลางภาพ 50%). คลิกรูปเพื่อเปิดภาพเต็ม, คลิก "เปิด task" เพื่อไปแก้ใน Label Studio.
ถ้าเส้นแบ่ง BLUR / OK ไม่ถูก ให้ปรับ --max-blur</p>
<div class="nav"><button id="prev">&laquo; ก่อนหน้า</button><span id="info"></span>
<button id="next">ถัดไป &raquo;</button></div>
<div class="grid" id="grid"></div>
<div class="nav"><button id="prev2">&laquo; ก่อนหน้า</button><button id="next2">ถัดไป &raquo;</button></div>
<script>
const D={data}, P={per_page}; let pg=0;
const C={{BLUR:"#c0392b",OK:"#27ae60"}};
function esc(x){{return x.replace(/[&<>"]/g,c=>({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}})[c]);}}
function show(){{
  const n=Math.max(1,Math.ceil(D.length/P)); pg=Math.min(Math.max(pg,0),n-1);
  document.getElementById("info").textContent="หน้า "+(pg+1)+" / "+n;
  document.getElementById("grid").innerHTML=D.slice(pg*P,pg*P+P).map(r=>{{
    const c=C[r.s]||"#888";
    const lk=r.k?' <a target="_blank" href="'+esc(r.k)+'">เปิด task '+esc(r.i)+' &#8599;</a>':' <small>(ไม่พบ task)</small>';
    return '<div class="card" style="border-color:'+c+'"><a target="_blank" href="'+r.u+'">'+
      '<img loading="lazy" src="'+encodeURI(r.t)+'"></a><div><b style="color:'+c+'">'+r.s+'</b> blur '+
      r.b.toFixed(2)+'px'+lk+'<br><small>'+esc(r.n)+'</small></div></div>';}}).join("");
  window.scrollTo(0,0);
}}
for (const id of ["prev","prev2"]) document.getElementById(id).onclick=()=>{{pg--;show();}};
for (const id of ["next","next2"]) document.getElementById(id).onclick=()=>{{pg++;show();}};
show();
</script>"""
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
    ap = argparse.ArgumentParser(description="ตรวจความคมชัดและคัดภาพเบลอออกจาก dataset YOLO")
    ap.add_argument("--images", type=Path, default=ROOT / "custom_data" / "images",
                    help="โฟลเดอร์ภาพ (ค่าเริ่มต้น: custom_data\\images)")
    ap.add_argument("--labels", type=Path, default=None,
                    help="โฟลเดอร์ label (ค่าเริ่มต้น: โฟลเดอร์ labels ข้างๆ images)")
    ap.add_argument("--max-blur", type=float, default=1.6,
                    help="blur_px มากกว่านี้ = เบลอ (ค่าเริ่มต้น 1.6; ภาพคมปกติ ~1.0-1.2)")
    ap.add_argument("--size", type=int, default=640, help="ย่อด้านยาวเหลือเท่านี้ก่อนวัด (ค่าเริ่มต้น 640)")
    ap.add_argument("--move", action="store_true", help="ย้ายภาพเบลอ + label ออกไป blur_rejected\\")
    ap.add_argument("--apply-exclude", action="store_true",
                    help="แค่ย้ายภาพที่อยู่ใน blur_exclude.txt ออก (ไม่คำนวณใหม่)")
    ap.add_argument("--out", type=Path, default=ROOT / "blur_output",
                    help="โฟลเดอร์เก็บผล (ค่าเริ่มต้น: blur_output) แต่ละรอบจะได้โฟลเดอร์ย่อยตามเวลา")
    ap.add_argument("--exclude-file", type=Path, default=None,
                    help="รายชื่อภาพที่คัดออก (ค่าเริ่มต้น: blur_output\\blur_exclude.txt)")
    ap.add_argument("--review-limit", type=int, default=600, help="จำนวนภาพสูงสุดในหน้า review")
    ap.add_argument("--per-page", type=int, default=60, help="จำนวนรูปต่อหน้าใน review")
    ap.add_argument("--no-review", action="store_true", help="ไม่ต้องทำหน้า review/รูปย่อ")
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
    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = a.out.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    if a.exclude_file is None:
        a.exclude_file = out_root / "blur_exclude.txt"
    exclude = load_exclude(a.exclude_file)

    # ---- mode 3: apply existing exclude list only
    if a.apply_exclude:
        targets = [p for p in images if p.stem in exclude]
        dest = out_root / f"exclude_{stamp}" / "rejected"
        for p in targets:
            move_pair(p, images_dir, labels_dir, dest)
        print(f"blur_exclude.txt มี {len(exclude)} ชื่อ -> ย้ายออกจาก dataset {len(targets)} ภาพ"
              + (f" ไปที่ {dest}" if targets else ""))
        return 0

    # ---- โฟลเดอร์ของรอบนี้:  blur_output\<เวลา>\
    run_dir = out_root / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    a.report = run_dir / "blur_report.csv"
    a.review = run_dir / "blur_review.html"

    # ---- score every image
    print(f"กำลังวัดความคมชัด {len(images)} ภาพ ({a.workers} processes) ...")
    thumb_dir = None
    if not a.no_review:
        thumb_dir = run_dir / "thumbs"
        thumb_dir.mkdir(parents=True, exist_ok=True)
    # ทำรูปย่อให้ทุกภาพตอนอ่านอยู่แล้ว (ไม่ต้องอ่านไฟล์ซ้ำ)
    jobs = [(p, a.size, thumb_dir, f"{i:06d}.jpg") for i, p in enumerate(images)]
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        for i, r in enumerate(ex.map(_score_one, jobs, chunksize=8), 1):
            results.append(r)
            if i % 200 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)

    rows = []
    for i, (path, b, n, readable) in enumerate(results):
        if not readable:
            status = "READ_ERROR"
        elif b is None:
            status = "NO_EDGES"
        else:
            status = "BLUR" if b > a.max_blur else "OK"
        rows.append({"status": status, "blur": b if b is not None else -1.0, "edges": n, "path": path,
                     "thumb": f"{i:06d}.jpg"})
    tj = find_tasks_json(images_dir, a.tasks_json)
    tmap = load_task_map(tj)
    for r in rows:
        r["task_id"] = task_id_for(r["path"], tmap)
        r["task_url"] = task_url(r["task_id"], a.base_url, a.project_id)
    rows.sort(key=lambda r: -r["blur"])
    blurry = [r for r in rows if r["status"] == "BLUR"]
    errors = [r for r in rows if r["status"] == "READ_ERROR"]
    empty = [r for r in rows if r["status"] == "NO_EDGES"]
    vals = [r["blur"] for r in rows if r["blur"] >= 0]

    with a.report.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["status", "blur_px", "edge_points", "task_id", "task_url", "path"])
        for r in rows:
            w.writerow([r["status"], f'{r["blur"]:.3f}', r["edges"], r["task_id"], r["task_url"], r["path"]])
    # รายการ task ที่ควรเปิดดูใน Label Studio
    (run_dir / "blur_tasks.txt").write_text(
        "".join(f'{r["task_id"] or "-"}\t{r["blur"]:.2f}px\t{r["task_url"] or Path(r["path"]).name}\n'
                for r in rows if r["status"] == "BLUR"), encoding="utf-8")
    if thumb_dir is not None:
        write_review_html(a.review, [r for r in rows if r["blur"] >= 0], images_dir,
                          a.review_limit, thumb_dir, a.per_page)

    if vals:
        q = np.percentile(vals, [50, 95, 99, 100])
        print(f"\nblur_px: median={q[0]:.2f}  p95={q[1]:.2f}  p99={q[2]:.2f}  max={q[3]:.2f}")
    print(f"เกณฑ์: blur_px > {a.max_blur} = เบลอ")
    print(f"ทั้งหมด {len(rows)} ภาพ | เบลอ {len(blurry)} ({100 * len(blurry) / len(rows):.1f}%)"
          f" | ไม่มีขอบ/ภาพว่าง {len(empty)} (ไม่คัดออก) | อ่านไม่ได้ {len(errors)}")
    if errors:
        print("  * ไฟล์ที่อ่านไม่ได้อาจเสีย (PNG CRC error) ดูรายชื่อใน report - สคริปต์ไม่ย้ายไฟล์พวกนี้")
    summary = {"tasks_json": str(tj) if tj else None,
               "blur_with_task_id": sum(1 for r in blurry if r["task_id"]), "time": stamp, "images_dir": str(images_dir), "max_blur": a.max_blur,
               "total": len(rows), "blur": len(blurry), "no_edges": len(empty),
               "read_error": len(errors), "moved": bool(a.move)}
    if vals:
        summary.update({"median_blur_px": round(float(q[0]), 3), "max_blur_px": round(float(q[3]), 3)})
    (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"ผลรอบนี้: {run_dir}")
    print("  blur_report.csv  blur_review.html  blur_tasks.txt  summary.json" + ("  thumbs\\" if thumb_dir else ""))
    if tj:
        print(f"ลิงก์ Label Studio จาก {tj.name}: ภาพเบลอหา task เจอ "
              f"{sum(1 for r in blurry if r['task_id'])}/{len(blurry)}")
    else:
        print("! ไม่พบ Label Studio JSON - รายงานจะไม่มีลิงก์ไป task (ใส่ --tasks-json)")

    if not a.move:
        print("\nเปิด blur_review.html แล้วคลิก 'เปิด task' เพื่อลบ/แก้ภาพใน Label Studio")
        return 0

    dest = run_dir / "rejected"
    n_lbl = 0
    for r in blurry:
        p = Path(r["path"])
        n_lbl += move_pair(p, images_dir, labels_dir, dest)
        exclude.add(p.stem)
    save_exclude(a.exclude_file, exclude)
    print(f"\nย้ายแล้ว {len(blurry)} ภาพ + {n_lbl} label -> {dest}")
    print(f"บันทึกชื่อใน {a.exclude_file} (ทั้งหมด {len(exclude)} ชื่อ)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
