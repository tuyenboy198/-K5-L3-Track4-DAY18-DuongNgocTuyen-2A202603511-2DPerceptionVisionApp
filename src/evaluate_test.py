"""Đo TEST một lượt với model và ngưỡng đã chốt trên val.

    python src/evaluate_test.py

Đọc models/final.pt và models/conf.txt. Không đổi gì sau khi xem kết quả này.
Ghi docs/test-metrics.txt, docs/test-predictions.csv và ảnh lỗi docs/errors/*.jpg.
"""
from __future__ import annotations

import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")

import csv
import datetime as dt
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from common import MODEL, ROOT, load_conf  # noqa: E402
from predict_lib import format_metrics, metrics, predict_folder  # noqa: E402


def annotate(row: dict, conf: float, dst: Path) -> None:
    im = Image.open(row["path"]).convert("RGB")
    im.thumbnail((512, 512))
    canvas = Image.new("RGB", (im.width, im.height + 54), "white")
    canvas.paste(im, (0, 54))
    d = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    action = "tự quyết (SAI)" if row["conf"] >= conf else "đẩy sang kiểm tra tay"
    d.text((6, 4), f"thật: {row['true']}  ->  dự đoán: {row['pred']} ({row['conf']:.2f})", fill="black", font=font)
    d.text((6, 28), f"{row['path'].parent.parent.parent.name}/{row['path'].name} · {action}", fill="#b00", font=font)
    canvas.save(dst, quality=90)


def main() -> None:
    model = YOLO(str(MODEL))
    conf = load_conf()
    classes = [model.names[i] for i in range(len(model.names))]
    # bỏ ảnh bị loại khi rà nhãn test (docs/data/test-review.csv); ảnh ghép đi theo ảnh gốc của nó
    with open(ROOT / "docs/data/test-review.csv", encoding="utf-8") as f:
        excluded = {r["file"].split("/", 1)[1] for r in csv.DictReader(f) if r["decision"] == "exclude"}
    real = predict_folder(model, ROOT / "dataset/cls/test")
    bg = predict_folder(model, ROOT / "dataset/cls_bg/test")
    n_before = len(real) + len(bg)
    real = [r for r in real if r["path"].name not in excluded]
    bg = [r for r in bg if r["path"].name.replace("_bg0", "") not in excluded]
    tn = [r for r in real if not r["path"].name.startswith("web_")]
    web = [r for r in real if r["path"].name.startswith("web_")]
    m_real = metrics(real, classes, conf)

    head = [f"Đo test lúc {dt.datetime.now().isoformat(timespec='seconds')}",
            f"model: models/final.pt · ngưỡng (models/conf.txt, chọn trên val): {conf:.2f}",
            f"ảnh test sau khi rà nhãn: {len(real) + len(bg)} (đã loại {n_before - len(real) - len(bg)} theo "
            f"docs/data/test-review.csv)",
            f"Kết quả test: Accuracy = {m_real['accuracy']:.4f} (ảnh thật TrashNet + web, {m_real['n']} ảnh, "
            f"không dùng ngưỡng)",
            f"Kết quả test: accuracy trên ảnh tự quyết = {m_real['accepted_accuracy']:.4f}, "
            f"tỉ lệ tự quyết = {m_real['coverage']:.4f} (ngưỡng {conf:.2f})", ""]
    parts = [format_metrics("TEST ảnh thật (TrashNet + web)", m_real, classes)]
    for title, rows in (("TEST TrashNet (nền trắng)", tn), ("TEST web (nền thật, viola77)", web),
                        ("TEST ảnh ghép nền (sinh từ ảnh TrashNet test)", bg),
                        ("TEST gộp cả ba", real + bg)):
        parts += ["", format_metrics(title, metrics(rows, classes, conf), classes)]
    text = "\n".join(head + parts)
    (ROOT / "docs/test-metrics.txt").write_text(text + "\n", encoding="utf-8")

    with open(ROOT / "docs/test-predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set", "file", "true", "pred", "conf", "auto_decided", "correct"])
        for name, rows in (("trashnet", tn), ("web", web), ("bg", bg)):
            for r in rows:
                w.writerow([name, f"{r['true']}/{r['path'].name}", r["true"], r["pred"], f"{r['conf']:.4f}",
                            int(r["conf"] >= conf), int(r["true"] == r["pred"])])

    err_dir = ROOT / "docs/errors"
    if err_dir.exists():
        shutil.rmtree(err_dir)
    err_dir.mkdir(parents=True)
    wrong = [r for r in real + bg if r["true"] != r["pred"]]
    wrong.sort(key=lambda r: -r["conf"])          # lỗi tự tin nhất trước: nguy hiểm nhất cho app
    for i, r in enumerate(wrong):
        tag = "bg" if "_bg" in r["path"].stem else ("web" if r["path"].name.startswith("web_") else "tn")
        annotate(r, conf, err_dir / f"{i:03d}_{tag}_{r['true']}_as_{r['pred']}.jpg")
    print(text)
    print(f"\n{len(wrong)} ảnh sai được lưu ở {err_dir}")


if __name__ == "__main__":
    main()
