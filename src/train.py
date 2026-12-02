"""Fine-tune YOLO classification trên dataset/cls (train) và chọn checkpoint theo val.

    python src/train.py --name s_bg                                   # yolo26s + ảnh ghép nền (cấu hình chốt)
    python src/train.py --name s_nobg --data dataset/cls_nobg         # thí nghiệm: không ảnh ghép
    python src/train.py --name n_bg --weights yolo26n-cls.pt          # thí nghiệm: model nhỏ hơn

Sau khi train, chép best.pt -> models/<name>.pt, results.csv -> docs/train-logs/<name>.csv.
Checkpoint tốt nhất chọn theo top-1 accuracy trên val (Ultralytics). Không dùng test ở bước này.
"""
from __future__ import annotations

import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="dataset/cls")
    ap.add_argument("--weights", default="yolo26s-cls.pt")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--device", default="0")
    ap.add_argument("--name", default="s_bg")
    a = ap.parse_args()

    data = str((ROOT / a.data).resolve())
    model = YOLO(a.weights)
    model.train(data=data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                workers=0, seed=0, deterministic=True, patience=10,
                project=str(ROOT / "runs/train"), name=a.name, exist_ok=True,
                # ảnh chụp vật đơn lẻ: lật ngang/dọc và đổi màu nhẹ đều không đổi nhãn
                fliplr=0.5, flipud=0.5, hsv_h=0.015, hsv_s=0.5, hsv_v=0.4, erasing=0.3)
    save_dir = Path(model.trainer.save_dir)
    (ROOT / "models").mkdir(exist_ok=True)
    shutil.copy2(save_dir / "weights/best.pt", ROOT / f"models/{a.name}.pt")
    logs = ROOT / "docs/train-logs"
    logs.mkdir(parents=True, exist_ok=True)
    shutil.copy2(save_dir / "results.csv", logs / f"{a.name}.csv")
    shutil.copy2(save_dir / "args.yaml", logs / f"{a.name}-args.yaml")
    print("saved", ROOT / f"models/{a.name}.pt")


if __name__ == "__main__":
    main()
