"""Tuyển chọn TrashNet + ảnh web viola77, gán lại nhãn, chia train/val/test theo nhóm nguồn, sinh ảnh ghép nền.

    python src/prepare_data.py

Đầu vào : data/raw/dataset-resized/<class>/<class><index>.jpg     (TrashNet, MIT)
          data/raw/viola77/train-0.parquet                         (viola77data/recycling-dataset, Apache-2.0)
Đầu ra  : dataset/cls/{train,val,test}/<class>/...     ảnh gốc đã tuyển chọn (+ ảnh ghép trong train)
          dataset/cls_bg/{val,test}/<class>/...          ảnh ghép nền từ ảnh val/test (chỉ dùng để đo)
          docs/data/splits.csv                           mỗi ảnh: lớp, nhóm nguồn, split, lý do loại (nếu có)
          docs/data/curation-summary.txt                 số lượng sau từng bước

Mọi bước dùng seed cố định nên chạy lại cho ra cùng kết quả.
"""
from __future__ import annotations

import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")

import csv
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import imagehash
import numpy as np
from PIL import Image, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/dataset-resized"
VIOLA_PARQUET = ROOT / "data/raw/viola77/train-0.parquet"
VIOLA_DIR = ROOT / "data/raw/viola77/images"
# Gán lại 11 lớp của viola77 về 6 lớp của app (quyết định của tác giả, xem REPORT mục 2).
VIOLA_MAP = {
    "aluminium": "metal",
    "cardboard": "cardboard",
    "glass": "glass",
    "hard plastic": "plastic",
    "soft plastics": "plastic",
    "paper": "paper",
    "paper towel": "trash",        # giấy lau đã dùng: bẩn, không tái chế
    "disposable plates": "trash",  # đĩa dùng một lần dính thức ăn
    "takeaway cups": "trash",      # cốc giấy tráng nhựa: cơ sở thu mua không nhận
    "polystyrene": "trash",        # xốp: hầu như không được thu mua ở VN
    "batteries": None,             # rác nguy hại, thu gom riêng: loại khỏi bài toán
}
OUT = ROOT / "dataset/cls"
OUT_BG = ROOT / "dataset/cls_bg"
DOCS = ROOT / "docs/data"
CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SEED = 18
BLOCK = 10            # số ảnh liên tiếp theo thứ tự chụp được coi là một "buổi"
NEAR_DUP = 6          # khoảng cách pHash <= ngưỡng này: cùng nhóm nguồn
EXACT_DUP = 0         # pHash trùng hệt và cùng lớp: giữ một ảnh
SPLIT = {"train": 0.70, "val": 0.15, "test": 0.15}
COMPOSITES_PER_TRAIN_IMAGE = 1
COMPOSITES_PER_EVAL_IMAGE = 1


# ---------- 1. đọc và tuyển chọn ----------
def index_of(path: Path) -> int:
    m = re.search(r"(\d+)$", path.stem)
    return int(m.group(1)) if m else 0


def extract_viola() -> None:
    """Giải parquet viola77 ra data/raw/viola77/images/<lớp gốc>/<tên>.jpg, cạnh dài tối đa 512 px."""
    if VIOLA_DIR.exists() or not VIOLA_PARQUET.exists():
        return
    import io
    import json

    import pyarrow.parquet as pq
    table = pq.read_table(VIOLA_PARQUET)
    meta = json.loads(table.schema.metadata[b"huggingface"])
    names = meta["info"]["features"]["label"]["names"]
    for k, (img, label) in enumerate(zip(table.column("image").to_pylist(), table.column("label").to_pylist())):
        orig = names[label]
        dst = VIOLA_DIR / orig
        dst.mkdir(parents=True, exist_ok=True)
        stem = Path(img.get("path") or f"{k:05d}.jpg").stem
        try:
            im = Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        except Exception:  # noqa: BLE001
            continue
        im.thumbnail((512, 512))
        im.save(dst / f"{stem}.jpg", quality=92)


def raw_list() -> list[dict]:
    out = []
    for cls in CLASSES:
        for p in sorted((RAW / cls).glob("*.jpg"), key=index_of):
            out.append({"path": p, "cls": cls, "orig": cls, "src": "trashnet", "idx": index_of(p),
                        "out": p.name})
    extract_viola()
    if VIOLA_DIR.exists():
        for orig, cls in VIOLA_MAP.items():
            slug = orig.replace(" ", "-")
            for k, p in enumerate(sorted((VIOLA_DIR / orig).glob("*.jpg"))):
                out.append({"path": p, "cls": cls, "orig": orig, "src": "web", "idx": k,
                            "out": f"web_{slug}_{p.name}"})
    return out


def load_items() -> list[dict]:
    items = []
    for base in raw_list():
        if True:
            p = base["path"]
            item = {**base, "drop": ""}
            if item["cls"] is None:
                item["drop"] = "lớp pin bị loại khỏi bài toán"
                items.append(item)
                continue
            try:
                with Image.open(p) as im:
                    im = im.convert("RGB")
                    item["size"] = im.size
                    item["hash"] = imagehash.phash(im)
                    arr = np.asarray(im.resize((32, 32)), dtype=np.float32)
                    if arr.std() < 4:
                        item["drop"] = "ảnh gần như một màu"
            except Exception as e:  # noqa: BLE001
                item["drop"] = f"không đọc được: {e}"
            items.append(item)
    return items


class DSU:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def curate_and_group(items: list[dict]) -> None:
    keep = [i for i, it in enumerate(items) if not it["drop"]]
    # 1a. bỏ ảnh trùng hệt trong cùng lớp
    seen: dict[tuple[str, str], int] = {}
    for i in keep:
        key = (items[i]["cls"], str(items[i]["hash"]))
        if key in seen:
            items[i]["drop"] = f"trùng hệt {items[seen[key]]['out']}"
        else:
            seen[key] = i
    keep = [i for i in keep if not items[i]["drop"]]
    # 1b. ảnh trùng hệt nhưng khác lớp: nhãn mâu thuẫn, bỏ cả hai
    by_hash = defaultdict(list)
    for i in keep:
        by_hash[str(items[i]["hash"])].append(i)
    for group in by_hash.values():
        if len({items[i]["cls"] for i in group}) > 1:
            for i in group:
                items[i]["drop"] = "trùng ảnh nhưng khác nhãn"
    keep = [i for i in keep if not items[i]["drop"]]

    # 2. nhóm nguồn = (TrashNet) khối BLOCK ảnh liên tiếp trong cùng lớp ∪ ảnh gần trùng (mọi lớp, mọi nguồn)
    #    Ảnh web tải từ máy tìm kiếm không có thứ tự chụp: mỗi ảnh một nhóm trừ khi gần trùng ảnh khác.
    dsu = DSU(len(items))
    blocks: dict[tuple[str, int], int] = {}
    for i in keep:
        if items[i]["src"] != "trashnet":
            continue
        key = (items[i]["cls"], (items[i]["idx"] - 1) // BLOCK)
        if key in blocks:
            dsu.union(i, blocks[key])
        else:
            blocks[key] = i
    hashes = np.array([np.asarray(items[i]["hash"].hash, dtype=bool).ravel() for i in keep])
    near_pairs = 0
    for a in range(len(keep)):
        d = (hashes[a + 1:] != hashes[a]).sum(axis=1)
        for off in np.nonzero(d <= NEAR_DUP)[0]:
            dsu.union(keep[a], keep[a + 1 + off])
            near_pairs += 1
    for i in keep:
        items[i]["group"] = f"g{dsu.find(i):04d}"
    items[0].setdefault("_near_pairs", near_pairs)


def split_groups(items: list[dict]) -> None:
    """Chia nguyên nhóm, cân theo lớp chiếm đa số trong nhóm."""
    rng = random.Random(SEED)
    groups: dict[str, list[dict]] = defaultdict(list)
    for it in items:
        if not it["drop"]:
            groups[it["group"]].append(it)
    by_cls: dict[tuple[str, str], list[str]] = defaultdict(list)
    for g, members in groups.items():
        major = Counter((m["src"], m["cls"]) for m in members).most_common(1)[0][0]
        by_cls[major].append(g)
    for key in sorted(by_cls):
        gs = sorted(by_cls[key])
        rng.shuffle(gs)
        total = sum(len(groups[g]) for g in gs)
        counts = {"val": 0, "test": 0}
        for g in gs:
            n = len(groups[g])
            if counts["test"] + n <= SPLIT["test"] * total + BLOCK / 2:
                split = "test"
            elif counts["val"] + n <= SPLIT["val"] * total + BLOCK / 2:
                split = "val"
            else:
                split = "train"
            if split in counts:
                counts[split] += n
            for m in groups[g]:
                m["split"] = split


# ---------- 2. ảnh ghép nền ----------
MASK_MIN, MASK_MAX = 0.04, 0.85     # ngoài khoảng này coi như tách thất bại


def object_mask(im: Image.Image) -> Image.Image | None:
    """Tách vật khỏi nền posterboard trắng/xám của TrashNet bằng GrabCut.

    Khởi tạo: điểm ít bão hòa + sáng gần màu nền -> "có lẽ nền", còn lại -> "có lẽ vật";
    viền 4 px ít bão hòa -> "chắc chắn nền". Trả None nếu tỉ lệ vật quá nhỏ hoặc quá lớn.
    """
    rgb = np.asarray(im.convert("RGB"))
    h, w, _ = rgb.shape
    small = cv2.resize(rgb, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    s, v = hsv[..., 1], hsv[..., 2]
    v_bg = np.percentile(v, 90)
    bg_like = (s < 40) & (v > 0.72 * v_bg)
    init = np.where(bg_like, cv2.GC_PR_BGD, cv2.GC_PR_FGD).astype(np.uint8)
    edge = np.zeros_like(bg_like)
    edge[:4], edge[-4:], edge[:, :4], edge[:, -4:] = True, True, True, True
    init[edge & bg_like] = cv2.GC_BGD
    if (init == cv2.GC_PR_FGD).mean() < 0.01:
        return None
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(cv2.cvtColor(small, cv2.COLOR_RGB2BGR), init, None, bgd, fgd, 4, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        return None
    fg = np.isin(init, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    # giữ thành phần lớn nhất, lấp lỗ
    n, lab, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return None
    biggest = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    fg = (lab == biggest).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    fg = cv2.drawContours(np.zeros_like(fg), contours, -1, 1, thickness=-1)
    if not MASK_MIN <= fg.mean() <= MASK_MAX:
        return None
    fg = cv2.resize(fg * 255, (w, h), interpolation=cv2.INTER_LINEAR)
    return Image.fromarray(fg).filter(ImageFilter.GaussianBlur(2))


def background(rng: np.random.Generator, size: tuple[int, int]) -> Image.Image:
    w, h = size
    kind = rng.integers(0, 5)
    yy, xx = np.mgrid[:h, :w].astype(np.float32)
    base = rng.uniform(40, 220, 3)
    if kind == 0:     # vân gỗ
        f = rng.uniform(0.02, 0.06)
        wave = np.sin(xx * f + 4 * np.sin(yy * 0.01 + rng.uniform(0, 6))) * 0.5 + 0.5
        base = np.array([rng.uniform(110, 190), rng.uniform(70, 130), rng.uniform(30, 80)])
        img = base * (0.7 + 0.3 * wave[..., None])
    elif kind == 1:   # gạch lát
        s = rng.integers(40, 110)
        tile = ((xx // s + yy // s) % 2)[..., None]
        grout = ((xx % s < 3) | (yy % s < 3))[..., None]
        img = base * (0.85 + 0.15 * tile)
        img = np.where(grout, img * 0.6, img)
    elif kind == 2:   # vải sọc
        s = rng.uniform(6, 25)
        stripe = (np.sin((xx * np.cos(0.6) + yy * np.sin(0.6)) / s) > 0)[..., None]
        other = rng.uniform(40, 220, 3)
        img = np.where(stripe, base, other)
    elif kind == 3:   # gradient như ánh đèn
        g = (xx / w * rng.uniform(-1, 1) + yy / h * rng.uniform(-1, 1))[..., None]
        img = base * (0.75 + 0.35 * g)
    else:             # bê tông/nhựa đường: nhiễu nhiều tầng
        img = np.zeros((h, w, 1), np.float32)
        for scale in (4, 16, 64):
            small = rng.normal(0, 1, (h // scale + 1, w // scale + 1)).astype(np.float32)
            up = np.asarray(Image.fromarray(small).resize((w, h), Image.BILINEAR))
            img += up[..., None] * (scale / 64)
        img = base * (0.8 + 0.12 * img)
    noise = rng.normal(0, 6, (h, w, 3))
    return Image.fromarray(np.clip(img + noise, 0, 255).astype(np.uint8))


def composite(path: Path, rng: np.random.Generator) -> Image.Image | None:
    im = Image.open(path).convert("RGB")
    mask = object_mask(im)
    if mask is None:
        return None
    bg = background(rng, im.size)
    scale = rng.uniform(0.6, 1.0)
    angle = rng.uniform(-25, 25)
    obj = im.resize((int(im.width * scale), int(im.height * scale)))
    m = mask.resize(obj.size)
    obj = obj.rotate(angle, expand=True)
    m = m.rotate(angle, expand=True)
    x = int(rng.integers(0, max(1, bg.width - obj.width + 1))) if bg.width > obj.width else (bg.width - obj.width) // 2
    y = int(rng.integers(0, max(1, bg.height - obj.height + 1))) if bg.height > obj.height else (bg.height - obj.height) // 2
    # bóng đổ nhẹ
    shadow = Image.new("RGB", obj.size, (0, 0, 0))
    sm = m.filter(ImageFilter.GaussianBlur(12)).point(lambda v: int(v * 0.45))
    bg.paste(shadow, (x + 8, y + 10), sm)
    bg.paste(obj, (x, y), m)
    # ánh sáng: đổi độ sáng toàn ảnh
    arr = np.asarray(bg, np.float32) * rng.uniform(0.7, 1.15)
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def main() -> None:
    if not RAW.exists():
        raise SystemExit(f"Chưa có {RAW}. Tải dataset-resized.zip theo REPORT mục 8.")
    items = load_items()
    curate_and_group(items)
    split_groups(items)
    for d in (OUT, OUT_BG):
        if d.exists():
            shutil.rmtree(d)
    rng = np.random.default_rng(SEED)
    n_comp = Counter()
    for it in items:
        if it["drop"]:
            continue
        dst = OUT / it["split"] / it["cls"]
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(it["path"], dst / it["out"])
        it["composites"] = 0
        if it["src"] != "trashnet":       # chỉ ảnh nền trắng mới cần ghép nền
            continue
        train = it["split"] == "train"
        dst_bg = dst if train else OUT_BG / it["split"] / it["cls"]
        dst_bg.mkdir(parents=True, exist_ok=True)
        it["composites"] = 0
        for k in range(COMPOSITES_PER_TRAIN_IMAGE if train else COMPOSITES_PER_EVAL_IMAGE):
            img = composite(it["path"], rng)
            if img is None:
                n_comp[f"{it['split']}_fail"] += 1
                break
            img.save(dst_bg / f"{Path(it['out']).stem}_bg{k}.jpg", quality=92)
            n_comp[it["split"]] += 1
            it["composites"] += 1

    # bản không có ảnh ghép, chỉ cho thí nghiệm so sánh ở mục 6 (cùng val)
    nobg = ROOT / "dataset/cls_nobg"
    if nobg.exists():
        shutil.rmtree(nobg)
    for s in ("train", "val"):
        shutil.copytree(OUT / s, nobg / s, ignore=shutil.ignore_patterns("*_bg*.jpg"))

    DOCS.mkdir(parents=True, exist_ok=True)
    with open(DOCS / "splits.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["raw_file", "source", "orig_class", "class", "dataset_file", "group", "split", "composites",
                    "dropped_reason"])
        for it in items:
            w.writerow([it["path"].relative_to(ROOT / "data/raw").as_posix(), it["src"], it["orig"], it["cls"] or "",
                        it["out"], it.get("group", ""),
                        it.get("split", "") if not it["drop"] else "", it.get("composites", 0), it["drop"]])

    kept = [it for it in items if not it["drop"]]
    lines = [
        f"Ảnh gốc (mọi nguồn): {len(items)}",
        f"Bị loại khi tuyển chọn: {len(items) - len(kept)}",
    ]
    for reason, n in Counter(re.sub(r" \S+\.jpg$", "", it["drop"]) for it in items if it["drop"]).items():
        lines.append(f"  - {reason}: {n}")
    lines.append(f"Ảnh giữ lại: {len(kept)}; nhóm nguồn: {len({it['group'] for it in kept})}; "
                 f"cặp gần trùng (pHash<={NEAR_DUP}): {items[0].get('_near_pairs', 0)}")
    lines.append("")
    lines.append("Ảnh theo nguồn: " + ", ".join(f"{k}={v}" for k, v in Counter(it["src"] for it in items).items()))
    remap = Counter((it["orig"], it["cls"] or "LOẠI") for it in items if it["src"] == "web")
    lines.append("Gán lại nhãn viola77 -> lớp app: " + ", ".join(f"{o}->{c} ({n})" for (o, c), n in sorted(remap.items())))
    for src in ("trashnet", "web", None):
        lines.append("")
        lines.append(f"[{src or 'tổng'}] split " + "  ".join(f"{c:>9}" for c in CLASSES) + "     tổng  nhóm")
        for s in SPLIT:
            sel = [it for it in kept if it["split"] == s and (src is None or it["src"] == src)]
            cnt = Counter(it["cls"] for it in sel)
            ng = len({it["group"] for it in sel})
            lines.append(f"{s:<13} " + "  ".join(f"{cnt[c]:>9}" for c in CLASSES) + f"  {sum(cnt.values()):>7}  {ng:>4}")
    lines.append("")
    lines.append(f"Ảnh ghép nền sinh ra: train {n_comp['train']} (dùng để train), "
                 f"val {n_comp['val']} và test {n_comp['test']} (chỉ dùng để đo)")
    lines.append(f"Ảnh không tách được vật (bỏ qua, không ghép): train {n_comp['train_fail']}, "
                 f"val {n_comp['val_fail']}, test {n_comp['test_fail']}")
    # kiểm tra rò rỉ: không nhóm nào nằm ở hai split
    gsplits = defaultdict(set)
    for it in kept:
        gsplits[it["group"]].add(it["split"])
    leak = [g for g, ss in gsplits.items() if len(ss) > 1]
    lines.append(f"Nhóm nằm ở hơn một split: {len(leak)}")
    text = "\n".join(lines)
    (DOCS / "curation-summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
