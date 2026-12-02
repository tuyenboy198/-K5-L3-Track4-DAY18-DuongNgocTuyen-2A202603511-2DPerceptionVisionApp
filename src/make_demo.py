"""Tạo demo GIF: chạy đúng logic của app (decide + đếm theo túi) trên một chuỗi ảnh.

    python src/make_demo.py               # ghi docs/demo/demo.gif và docs/demo/frames/*.jpg

Ảnh mẫu lấy từ TrashNet test (MIT) và ảnh ghép nền của chúng, chép sang docs/demo/examples/
để app Gradio hiển thị làm ví dụ.
"""
from __future__ import annotations

import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")

import random
import shutil
import sys
from collections import Counter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).parent))
from app import BAGS, decide  # noqa: E402
from common import ROOT, VI_NAME, load_conf  # noqa: E402

DEMO = ROOT / "docs/demo"


def font(size: int) -> ImageFont.FreeTypeFont:
    for name in ("arialbd.ttf", "arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def pick_examples() -> list[Path]:
    rng = random.Random(7)
    picks = []
    for cls in ["plastic", "paper", "metal", "glass", "cardboard", "trash"]:
        real = sorted((ROOT / "dataset/cls/test" / cls).glob(f"{cls}*.jpg"))
        bg = sorted((ROOT / "dataset/cls_bg/test" / cls).glob("*.jpg"))
        picks += rng.sample(real, 1) + rng.sample(bg, 1)
    rng.shuffle(picks)
    return picks


def frame(img_path: Path, d: dict, tally: Counter, thr: float, k: int, n: int) -> Image.Image:
    W, H = 960, 540
    canvas = Image.new("RGB", (W, H), (246, 247, 249))
    dr = ImageDraw.Draw(canvas)
    dr.rectangle([0, 0, W, 48], fill=(31, 111, 84))
    dr.text((16, 12), "Trợ lý phân loại rác tái chế", fill="white", font=font(22))
    dr.text((W - 150, 16), f"món {k}/{n}", fill="white", font=font(16))
    im = Image.open(img_path).convert("RGB")
    im.thumbnail((470, 420))
    canvas.paste(im, (16 + (470 - im.width) // 2, 64 + (420 - im.height) // 2))
    x = 506
    if d["auto"]:
        dr.rounded_rectangle([x, 64, W - 16, 170], 10, fill=(223, 244, 233))
        dr.text((x + 14, 74), f"✓ Bỏ vào túi: {d['bag']}", fill=(20, 90, 60), font=font(24))
        dr.text((x + 14, 110), f"{VI_NAME[d['cls']]} · tin cậy {d['conf']:.0%} (ngưỡng {thr:.0%})",
                fill=(40, 40, 40), font=font(16))
        dr.text((x + 14, 136), d["tip"][:52], fill=(80, 80, 80), font=font(14))
    else:
        dr.rounded_rectangle([x, 64, W - 16, 170], 10, fill=(253, 236, 214))
        dr.text((x + 14, 74), "! KIỂM TRA TAY", fill=(160, 80, 0), font=font(24))
        dr.text((x + 14, 110), f"tin cậy {d['conf']:.0%} < ngưỡng {thr:.0%}", fill=(40, 40, 40), font=font(16))
        dr.text((x + 14, 136), d["tip"][:64], fill=(80, 80, 80), font=font(12))
    dr.text((x, 186), "Đã phân loại trong phiên", fill=(40, 40, 40), font=font(16))
    y = 214
    for b in BAGS:
        hl = b == d["bag"]
        dr.rounded_rectangle([x, y, W - 16, y + 34], 6, fill=(255, 255, 255) if not hl else (255, 248, 200),
                             outline=(210, 210, 210))
        dr.text((x + 12, y + 7), b, fill=(30, 30, 30), font=font(16))
        dr.text((W - 60, y + 7), str(tally.get(b, 0)), fill=(30, 30, 30), font=font(16))
        y += 40
    dr.text((x, y + 6), f"Tổng: {sum(tally.values())} món", fill=(40, 40, 40), font=font(16))
    dr.text((16, H - 30), f"ảnh: {img_path.parent.parent.parent.name}/{img_path.parent.name}/{img_path.name}",
            fill=(120, 120, 120), font=font(12))
    return canvas


def main() -> None:
    thr = load_conf()
    picks = pick_examples()
    ex = DEMO / "examples"
    frames_dir = DEMO / "frames"
    for d in (ex, frames_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    tally = Counter()
    frames = []
    for k, p in enumerate(picks, 1):
        shutil.copy2(p, ex / f"{k:02d}_{p.name}")
        d = decide(str(p), thr)
        tally[d["bag"]] += 1
        f = frame(p, d, tally, thr, k, len(picks))
        f.save(frames_dir / f"{k:02d}.jpg", quality=88)
        frames.append(f)
        print(f"{p.name}: {'tự quyết' if d['auto'] else 'kiểm tra tay'} {d['cls']} {d['conf']:.2f} -> {d['bag']}")
    frames[0].save(DEMO / "demo.gif", save_all=True, append_images=frames[1:], duration=1800, loop=0)
    print("Tổng:", dict(tally), "->", DEMO / "demo.gif")


if __name__ == "__main__":
    main()
