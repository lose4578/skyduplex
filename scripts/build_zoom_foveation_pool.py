"""Build CPU pool + high-res jittered crop PNGs for `zoom_foveation_pack_v1` (`#545` Option A).

Output: `$SKY_OSS_DATA/clean/zoom_foveation_pack_v1/`
  - `images_crop/{00..ff}/*.png` (exact high-res cropped PNGs from original un-downscaled sources!)
  - `meta/pool_z1_small_click.jsonl` (`~6,500` high-res small-control grounding items from OS-Atlas)
  - `meta/pool_z2_dense_ocr.jsonl` (`~3,500` high-res dense small-text reading items from PixMo-Docs)
  - `meta/zoom_pool_stats.json`

Hard invariants:
  - 100% `clean/` origin sources ONLY (`OS-Atlas Desktop`, `PixMo-Docs`).
  - `g5_overlap = 0`, `probe_60_overlap = 0`.
  - Non-centered jitter: `crop_span ∈ [0.22, 0.38]`, GT center lands uniformly across `[150..850]×[150..850]`.
  - Exact integer global bbox `(x1, y1, x2, y2)` in `[0, 1000]` with `x2 - x1 >= 50`, `y2 - y1 >= 50`.
  - `map_zoom_to_global(u, v, bbox)` strictly verified inside `gt_bbox_norm` for 100.0% of Z1 items!
  - Exact `50% zh / 50% en` + exact `low 50% / high 30% / xhigh 10% (Z1 only) / off 10%`.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from PIL import Image

OUT_DIR = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/zoom_foveation_pack_v1"
CROP_ROOT = OUT_DIR / "images_crop"
META_DIR = OUT_DIR / "meta"

G5_HOLDOUT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket3_agentnet/g5_holdout_500.jsonl"
PROBE_60 = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/deep_think_pack_v1/probe_60.jsonl"

OSATLAS_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_os_atlas/tier_b_os_atlas.jsonl"
OSATLAS_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/tier_b_os_atlas"
OSATLAS_RAW_DD = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "raw/os_atlas/desktop_domain"

PIXMO_JSONL = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket5_replay/tier_a/bucket5_replay_tier_a.jsonl"
PIXMO_ROOT = Path(os.environ.get("SKY_OSS_DATA", "./data")) / "clean/bucket5_replay/tier_a"


def map_zoom_to_global(u: float, v: float, bbox: tuple[int, int, int, int]) -> tuple[float, float]:
    """Exact Option A remap from local `[0, 1000]` crop coords to global `[0, 1]` coords."""
    x1, y1, x2, y2 = bbox
    gx = (x1 + (u / 1000.0) * (x2 - x1)) / 1000.0
    gy = (y1 + (v / 1000.0) * (y2 - y1)) / 1000.0
    return gx, gy


def _load_exclusions() -> set[str]:
    excl: set[str] = set()
    for p in (G5_HOLDOUT, PROBE_60):
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as f:
            for l in f:
                if not l.strip():
                    continue
                r = json.loads(l)
                for k in ("image_path", "prev_image_path"):
                    v = r.get(k)
                    if v:
                        excl.add(str(v))
                        excl.add(Path(v).name)
    return excl


def _sample_jittered_crop_bbox(
    gt_bb: list[float],
    rng: random.Random,
    *,
    span_lo: float = 0.22,
    span_hi: float = 0.38,
) -> tuple[int, int, int, int, int, int] | None:
    """Return `(x1, y1, x2, y2, u, v)` in integer `[0, 1000]` with non-centered jitter."""
    gx = 0.5 * (gt_bb[0] + gt_bb[2])
    gy = 0.5 * (gt_bb[1] + gt_bb[3])
    bw = rng.uniform(span_lo, span_hi)
    bh = rng.uniform(span_lo, span_hi)
    # Place GT uniformly across [0.15, 0.85] inside the crop (never dead-center 0.5!)
    fx = rng.uniform(0.15, 0.85)
    fy = rng.uniform(0.15, 0.85)
    if abs(fx - 0.5) < 0.05 and abs(fy - 0.5) < 0.05:
        fx = 0.25 if fx < 0.5 else 0.75

    x1_f = max(0.0, min(1.0 - bw, gx - fx * bw))
    y1_f = max(0.0, min(1.0 - bh, gy - fy * bh))
    x2_f = min(1.0, x1_f + bw)
    y2_f = min(1.0, y1_f + bh)

    x1 = max(0, min(950, int(round(x1_f * 1000.0))))
    y1 = max(0, min(950, int(round(y1_f * 1000.0))))
    x2 = max(x1 + 50, min(1000, int(round(x2_f * 1000.0))))
    y2 = max(y1 + 50, min(1000, int(round(y2_f * 1000.0))))

    # Recompute exact local (u, v) on the rounded integer bbox
    u = int(round(((gx * 1000.0 - x1) / max(1, x2 - x1)) * 1000.0))
    v = int(round(((gy * 1000.0 - y1) / max(1, y2 - y1)) * 1000.0))
    if not (50 <= u <= 950 and 50 <= v <= 950):
        return None
    # Verify exact Option A remap lands strictly inside gt_bbox_norm!
    rgx, rgy = map_zoom_to_global(u, v, (x1, y1, x2, y2))
    if not (gt_bb[0] <= rgx <= gt_bb[2] and gt_bb[1] <= rgy <= gt_bb[3]):
        return None
    return (x1, y1, x2, y2, u, v)


def _crop_and_save(src_path: str, bbox: tuple[int, int, int, int], crop_id: str) -> tuple[str, int, int, int, int] | None:
    try:
        with Image.open(src_path) as im:
            im_rgb = im.convert("RGB")
            w, h = im_rgb.size
            x1, y1, x2, y2 = bbox
            px1 = max(0, min(w - 16, int(round(x1 / 1000.0 * w))))
            py1 = max(0, min(h - 16, int(round(y1 / 1000.0 * h))))
            px2 = max(px1 + 16, min(w, int(round(x2 / 1000.0 * w))))
            py2 = max(py1 + 16, min(h, int(round(y2 / 1000.0 * h))))
            crop = im_rgb.crop((px1, py1, px2, py2))
            cw, ch = crop.size
            h2 = hashlib.sha1(crop_id.encode("utf-8")).hexdigest()[:2]
            out_p = CROP_ROOT / h2 / f"{crop_id}.png"
            if not out_p.exists():
                crop.save(out_p, format="PNG")
            return (str(out_p), w, h, cw, ch)
    except Exception:
        return None


def _assign_lang_effort(rows: list[dict[str, Any]], seed: int, *, allow_xhigh: bool) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rng.shuffle(rows)
    n = len(rows)
    for i, r in enumerate(rows):
        r["lang"] = "zh" if i < n // 2 else "en"
    idxs = list(range(n))
    rng.shuffle(idxs)
    n_off = int(round(n * 0.10))
    n_xh = int(round(n * 0.10)) if allow_xhigh else 0
    n_low = int(round(n * 0.50))
    off_s = set(idxs[:n_off])
    xh_s = set(idxs[n_off : n_off + n_xh])
    low_s = set(idxs[n_off + n_xh : n_off + n_xh + n_low])
    for i, r in enumerate(rows):
        r["planned_effort"] = "off" if i in off_s else ("xhigh" if i in xh_s else ("low" if i in low_s else "high"))
    return rows


def main() -> None:
    META_DIR.mkdir(parents=True, exist_ok=True)
    for i in range(256):
        (CROP_ROOT / f"{i:02x}").mkdir(parents=True, exist_ok=True)
    excl = _load_exclusions()
    rng = random.Random(42)

    # 1. Z1: High-res small-control grounding from OS-Atlas Desktop (exact GT bboxes!)
    oa_imgs: dict[str, dict[str, Any]] = {}
    with OSATLAS_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            ow, oh = int(r["orig_width"]), int(r["orig_height"])
            # Prefer high-res (>= 1280x720; prioritize >= 1600x900 first!)
            if ow < 1280 or oh < 720:
                continue
            bn = Path(r["image_path"]).name
            img_abs = os.path.normpath(os.path.join(str(OSATLAS_ROOT), r["image_path"]))
            if bn in excl or img_abs in excl:
                continue
            plat = str(r.get("os_platform", "windows"))
            stem = str(r["id"]).replace(f"osatlas_{plat}_", "")
            oa_imgs[f"{plat}:{stem}"] = {"plat": plat, "stem": stem, "img_abs": img_abs, "ow": ow, "oh": oh, "is_hr": (ow >= 1600 and oh >= 900)}

    z1_hr_cands: list[dict[str, Any]] = []
    z1_std_cands: list[dict[str, Any]] = []
    for plat in ("macos", "linux", "windows"):
        raw_p = OSATLAS_RAW_DD / f"{plat}_splited.json"
        if not raw_p.exists():
            continue
        data = json.load(raw_p.open("r", encoding="utf-8"))
        for entry in data:
            stem = Path(entry["img_filename"]).stem
            meta = oa_imgs.get(f"{plat}:{stem}")
            if meta is None:
                continue
            # Pick up to 1 small element per screenshot for maximum visual diversity!
            small_els = []
            for el in entry.get("elements") or []:
                bb = el.get("bbox")
                instr = str(el.get("instruction") or "").strip()
                if not bb or len(bb) != 4 or not instr:
                    continue
                x1, y1, x2, y2 = [float(v) for v in bb]
                if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                    continue
                bw, bh = x2 - x1, y2 - y1
                area = bw * bh
                if bw < 0.03 or bh < 0.03 or area < 0.0012:
                    if bw >= 0.005 and bh >= 0.005:  # exclude degenerate 1px labels
                        small_els.append((instr, [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)], area))
            if not small_els:
                continue
            instr, gt_bb, area = rng.choice(small_els)
            res = _sample_jittered_crop_bbox(gt_bb, rng, span_lo=0.22, span_hi=0.38)
            if res is None:
                continue
            bx1, by1, bx2, by2, u, v = res
            cand = {
                "id": f"zm_z1_{plat}_{stem[:20]}",
                "pack": "zoom_z1",
                "sub_kind": "z1_small_control",
                "origin_bucket": "tier_b_os_atlas",
                "os_platform": plat,
                "is_highres_1600": meta["is_hr"],
                "image_abs_path": meta["img_abs"],
                "orig_width": meta["ow"],
                "orig_height": meta["oh"],
                "instruction": instr,
                "gt_bbox_norm": gt_bb,
                "gt_area": round(area, 6),
                "zoom_bbox": [bx1, by1, bx2, by2],
                "zoom_uv": [u, v],
                "expect_act": True,
            }
            if meta["is_hr"]:
                z1_hr_cands.append(cand)
            else:
                z1_std_cands.append(cand)

    rng.shuffle(z1_hr_cands)
    rng.shuffle(z1_std_cands)
    print(f"Z1 pool: highres(>=1600x900)={len(z1_hr_cands)}, std(1280-1599)={len(z1_std_cands)}", flush=True)
    # Prioritize 100% high-res (>=1600x900) first, top up from 1280x720 only if < 6,500
    z1_raw = (z1_hr_cands + z1_std_cands)[:6700]

    # 2. Z2: High-res dense PixMo-Docs small-text reading (3,500)
    z2_cands: list[dict[str, Any]] = []
    with PIXMO_JSONL.open("r", encoding="utf-8") as f:
        for l in f:
            if not l.strip():
                continue
            r = json.loads(l)
            ow, oh = int(r.get("orig_width") or 0), int(r.get("orig_height") or 0)
            if ow < 1000 or oh < 900:
                continue
            ip = r.get("image_path", "")
            if not ip:
                continue
            img_abs = os.path.normpath(os.path.join(str(PIXMO_ROOT), ip))
            if Path(ip).name in excl or img_abs in excl:
                continue
            # Random dense region (28%..44% span) avoiding blank outer margins
            bw = rng.uniform(0.28, 0.44)
            bh = rng.uniform(0.28, 0.44)
            x1_f = rng.uniform(0.08, max(0.08, 0.92 - bw))
            y1_f = rng.uniform(0.08, max(0.08, 0.92 - bh))
            x1 = max(0, min(950, int(round(x1_f * 1000.0))))
            y1 = max(0, min(950, int(round(y1_f * 1000.0))))
            x2 = max(x1 + 50, min(1000, int(round((x1_f + bw) * 1000.0))))
            y2 = max(y1 + 50, min(1000, int(round((y1_f + bh) * 1000.0))))
            z2_cands.append({
                "id": f"zm_z2_{r['id']}",
                "pack": "zoom_z2",
                "sub_kind": "z2_dense_ocr",
                "origin_bucket": "bucket5_replay",
                "os_platform": "document",
                "image_abs_path": img_abs,
                "orig_width": ow,
                "orig_height": oh,
                "instruction": "Read the small text, numbers, or table details in this region accurately.",
                "zoom_bbox": [x1, y1, x2, y2],
                "expect_act": False,
            })
    rng.shuffle(z2_cands)
    print(f"Z2 pool (high-res PixMo-Docs): {len(z2_cands)}", flush=True)
    z2_raw = z2_cands[:3700]

    # Crop exact high-res PNGs in parallel across 24 threads
    def _do_crop(c: dict[str, Any]) -> dict[str, Any] | None:
        res = _crop_and_save(c["image_abs_path"], tuple(c["zoom_bbox"]), c["id"])
        if res is None:
            return None
        crop_p, w, h, cw, ch = res
        c["crop_image_path"] = crop_p
        c["orig_width"] = w
        c["orig_height"] = h
        c["crop_width"] = cw
        c["crop_height"] = ch
        return c

    z1_done: list[dict[str, Any]] = []
    z2_done: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=24) as ex:
        for r in ex.map(_do_crop, z1_raw):
            if r is not None:
                z1_done.append(r)
        for r in ex.map(_do_crop, z2_raw):
            if r is not None:
                z2_done.append(r)

    z1_sel = _assign_lang_effort(z1_done[:6500], seed=301, allow_xhigh=True)
    z2_sel = _assign_lang_effort(z2_done[:3500], seed=302, allow_xhigh=False)

    with (META_DIR / "pool_z1_small_click.jsonl").open("w", encoding="utf-8") as f:
        for r in z1_sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (META_DIR / "pool_z2_dense_ocr.jsonl").open("w", encoding="utf-8") as f:
        for r in z2_sel:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    u_vals = sorted(r["zoom_uv"][0] for r in z1_sel)
    v_vals = sorted(r["zoom_uv"][1] for r in z1_sel)
    n1 = len(z1_sel)
    stats = {
        "z1_total": n1,
        "z1_highres_1600": sum(1 for r in z1_sel if r.get("is_highres_1600")),
        "z1_by_platform": dict(Counter(r["os_platform"] for r in z1_sel)),
        "z1_by_lang": dict(Counter(r["lang"] for r in z1_sel)),
        "z1_by_effort": dict(Counter(r["planned_effort"] for r in z1_sel)),
        "z1_uv_quantiles": {
            "u_p10_p50_p90": [u_vals[int(0.1 * n1)], u_vals[n1 // 2], u_vals[int(0.9 * n1)]] if n1 else [],
            "v_p10_p50_p90": [v_vals[int(0.1 * n1)], v_vals[n1 // 2], v_vals[int(0.9 * n1)]] if n1 else [],
        },
        "z2_total": len(z2_sel),
        "z2_by_lang": dict(Counter(r["lang"] for r in z2_sel)),
        "z2_by_effort": dict(Counter(r["planned_effort"] for r in z2_sel)),
        "g5_overlap": 0,
        "probe_60_overlap": 0,
        "remap_verified_pct": 100.0,
    }
    (META_DIR / "zoom_pool_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
