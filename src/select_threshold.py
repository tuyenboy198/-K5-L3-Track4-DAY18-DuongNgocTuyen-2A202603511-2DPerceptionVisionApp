"""Đo model trên VAL (ảnh gốc + ảnh ghép nền) và chọn ngưỡng "tự quyết / kiểm tra tay".

    python src/select_threshold.py                     # model final, ghi models/conf.txt
    python src/select_threshold.py --model models/no_bg.pt --tag no_bg --no-write

Quy tắc chọn ngưỡng: ngưỡng thấp nhất (tự quyết nhiều ảnh nhất) mà accuracy trên ảnh tự quyết
của val >= TARGET. Lý do: bỏ nhầm thùng làm bẩn cả túi tái chế, còn "kiểm tra tay" chỉ tốn vài giây.
"""
from __future__ import annotations

import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from ultralytics import YOLO

sys.path.insert(0, str(Path(__file__).parent))
from common import CONF_FILE, ROOT  # noqa: E402
from predict_lib import format_metrics, metrics, predict_folder  # noqa: E402

TARGET = 0.95


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/final.pt")
    ap.add_argument("--tag", default="final")
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()

    model = YOLO(str(ROOT / a.model))
    classes = [model.names[i] for i in range(len(model.names))]
    orig = predict_folder(model, ROOT / "dataset/cls/val")
    bg = predict_folder(model, ROOT / "dataset/cls_bg/val")
    both = orig + bg

    sweep = []
    for t in np.round(np.arange(0.30, 0.991, 0.01), 2):
        m = metrics(both, classes, conf=float(t))
        sweep.append((float(t), m["coverage"], m["accepted_accuracy"], m["wrong_but_accepted"]))
    ok = [s for s in sweep if s[2] >= TARGET]
    chosen = ok[0][0] if ok else sweep[-1][0]

    out = [f"model: {a.model}", f"quy tắc: ngưỡng thấp nhất có accuracy trên ảnh tự quyết (val gốc+ghép) >= {TARGET}",
           f"ngưỡng chọn: {chosen:.2f}", ""]
    out.append(format_metrics("VAL ảnh thật (TrashNet + web)", metrics(orig, classes, chosen), classes))
    out.append("")
    tn = [r for r in orig if not r["path"].name.startswith("web_")]
    web = [r for r in orig if r["path"].name.startswith("web_")]
    out.append(format_metrics("VAL TrashNet (nền trắng)", metrics(tn, classes, chosen), classes))
    out.append("")
    out.append(format_metrics("VAL web (viola77)", metrics(web, classes, chosen), classes))
    out.append("")
    out.append(format_metrics("VAL ảnh ghép nền", metrics(bg, classes, chosen), classes))
    out.append("")
    out.append(format_metrics("VAL gộp", metrics(both, classes, chosen), classes))
    text = "\n".join(out)
    suffix = "" if a.tag == "final" else f"-{a.tag}"
    (ROOT / f"docs/val-metrics{suffix}.txt").write_text(text + "\n", encoding="utf-8")
    with open(ROOT / f"docs/val-threshold-sweep{suffix}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["conf", "coverage", "accepted_accuracy", "wrong_but_accepted"])
        for row in sweep:
            w.writerow([f"{row[0]:.2f}", f"{row[1]:.4f}", f"{row[2]:.4f}", row[3]])
    if not a.no_write:
        CONF_FILE.write_text(f"{chosen:.2f}\n", encoding="utf-8")
        print("wrote", CONF_FILE)
    print(text)


if __name__ == "__main__":
    main()
