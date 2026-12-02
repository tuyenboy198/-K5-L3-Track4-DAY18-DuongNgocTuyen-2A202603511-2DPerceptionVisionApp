"""Hằng số dùng chung: lớp, cách quy lớp về thùng rác, đường dẫn model và ngưỡng."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models/final.pt"
CONF_FILE = ROOT / "models/conf.txt"

# Nhóm theo Luật Bảo vệ môi trường 2020 (Điều 75): rác tái chế được / rác thực phẩm / rác khác.
# Trong nhóm tái chế, app gợi ý thêm túi con theo vật liệu vì cơ sở thu mua phân loại theo vật liệu.
BINS = {
    "cardboard": ("Tái chế", "Giấy & bìa", "Gấp phẳng hộp, bỏ băng keo, giữ khô."),
    "paper":     ("Tái chế", "Giấy & bìa", "Giữ khô; giấy dính dầu mỡ bỏ rác khác."),
    "glass":     ("Tái chế", "Thủy tinh", "Tráng sạch, để riêng, cẩn thận mảnh vỡ."),
    "metal":     ("Tái chế", "Kim loại", "Tráng sạch lon, ép dẹt nếu được."),
    "plastic":   ("Tái chế", "Nhựa", "Tráng sạch, bỏ phần thức ăn thừa."),
    "trash":     ("Rác thải khác", "Rác khác", "Không tái chế được: bỏ túi rác sinh hoạt khác."),
}
VI_NAME = {"cardboard": "bìa carton", "paper": "giấy", "glass": "thủy tinh",
           "metal": "kim loại", "plastic": "nhựa", "trash": "rác khác"}


def load_conf(default: float = 0.5) -> float:
    try:
        return float(CONF_FILE.read_text(encoding="utf-8").split()[0])
    except (OSError, ValueError, IndexError):
        return default
