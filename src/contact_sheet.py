"""Vẽ ảnh kèm nhãn thành lưới để rà nhãn bằng mắt.

    python src/contact_sheet.py dataset/cls/test --only web --out docs/data/review/test   # rà từng ảnh test
"""
from __future__ import annotations

import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")

import argparse
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--only", choices=["web", "trashnet"], default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cols", type=int, default=8)
    ap.add_argument("--rows", type=int, default=6)
    a = ap.parse_args()
    paths = sorted((ROOT / a.folder).glob("*/*.jpg"))
    if a.only == "web":
        paths = [p for p in paths if p.name.startswith("web_")]
    elif a.only == "trashnet":
        paths = [p for p in paths if not p.name.startswith("web_")]
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    W, H, T = 200, 150, 30
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    per = a.cols * a.rows
    for page in range(0, len(paths), per):
        sheet = Image.new("RGB", (a.cols * W, a.rows * (H + T)), "white")
        d = ImageDraw.Draw(sheet)
        for k, p in enumerate(paths[page:page + per]):
            im = Image.open(p).convert("RGB")
            im.thumbnail((W, H))
            x, y = (k % a.cols) * W, (k // a.cols) * (H + T)
            sheet.paste(im, (x + (W - im.width) // 2, y + T))
            d.text((x + 3, y + 2), p.parent.name.upper(), fill="#b00", font=font)
            d.text((x + 3, y + 15), p.stem[:30], fill="black", font=font)
        sheet.save(out / f"sheet_{page // per:03d}.jpg", quality=85)
    print(f"{len(paths)} ảnh -> {out}")


if __name__ == "__main__":
    main()
