"""Dự đoán cả thư mục ảnh dạng <thư mục>/<lớp>/*.jpg và tính chỉ số."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from ultralytics import YOLO

from common import BINS


def predict_folder(model: YOLO, folder: Path, batch: int = 64) -> list[dict]:
    paths = sorted(p for p in folder.glob("*/*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    names = model.names
    rows = []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        for p, r in zip(chunk, model.predict([str(x) for x in chunk], verbose=False, imgsz=224)):
            probs = r.probs.data.cpu().numpy()
            top = int(probs.argmax())
            rows.append({"path": p, "true": p.parent.name, "pred": names[top],
                         "conf": float(probs[top]), "probs": probs})
    return rows


def metrics(rows: list[dict], classes: list[str], conf: float | None = None) -> dict:
    y = np.array([r["true"] for r in rows])
    p = np.array([r["pred"] for r in rows])
    c = np.array([r["conf"] for r in rows])
    out = {"n": len(rows), "accuracy": float((y == p).mean())}
    per = {}
    f1s = []
    for k in classes:
        tp = int(((p == k) & (y == k)).sum())
        fp = int(((p == k) & (y != k)).sum())
        fn = int(((p != k) & (y == k)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[k] = {"precision": prec, "recall": rec, "f1": f1, "support": int((y == k).sum())}
        f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s))
    out["per_class"] = per
    out["confusion"] = [[int(((y == a) & (p == b)).sum()) for b in classes] for a in classes]
    bin_true = np.array([BINS[k][1] for k in y])
    bin_pred = np.array([BINS[k][1] for k in p])
    out["bin_accuracy"] = float((bin_true == bin_pred).mean())
    if conf is not None:
        acc_mask = c >= conf
        out["conf"] = conf
        out["coverage"] = float(acc_mask.mean())
        out["accepted_accuracy"] = float((y[acc_mask] == p[acc_mask]).mean()) if acc_mask.any() else 0.0
        out["accepted_bin_accuracy"] = (float((bin_true[acc_mask] == bin_pred[acc_mask]).mean())
                                        if acc_mask.any() else 0.0)
        out["wrong_but_accepted"] = int(((y != p) & acc_mask).sum())
        out["wrong_sent_to_review"] = int(((y != p) & ~acc_mask).sum())
    return out


def format_metrics(title: str, m: dict, classes: list[str]) -> str:
    lines = [f"== {title} ==", f"ảnh: {m['n']}",
             f"top-1 accuracy (mọi ảnh, không dùng ngưỡng): {m['accuracy']:.4f}",
             f"macro-F1: {m['macro_f1']:.4f}",
             f"accuracy theo túi rác (giấy&bìa/thủy tinh/kim loại/nhựa/rác khác): {m['bin_accuracy']:.4f}"]
    if "conf" in m:
        lines += [f"ngưỡng conf = {m['conf']:.2f}: tự quyết {m['coverage']:.4f} số ảnh, "
                  f"accuracy trên ảnh tự quyết = {m['accepted_accuracy']:.4f}, "
                  f"sai nhưng vẫn tự quyết = {m['wrong_but_accepted']}, "
                  f"sai và được đẩy sang kiểm tra tay = {m['wrong_sent_to_review']}"]
    lines.append(f"{'class':<10} {'prec':>6} {'rec':>6} {'f1':>6} {'n':>5}")
    for k in classes:
        q = m["per_class"][k]
        lines.append(f"{k:<10} {q['precision']:6.3f} {q['recall']:6.3f} {q['f1']:6.3f} {q['support']:5d}")
    lines.append("confusion (dòng = nhãn thật, cột = dự đoán): " + " ".join(c[:5] for c in classes))
    for k, row in zip(classes, m["confusion"]):
        lines.append(f"{k:<10} " + " ".join(f"{v:5d}" for v in row))
    return "\n".join(lines)
