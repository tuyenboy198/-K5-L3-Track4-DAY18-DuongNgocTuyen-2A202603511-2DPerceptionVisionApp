"""Kết quả rà từng ảnh test web (viola77) bằng mắt trên lưới ảnh của src/contact_sheet.py.

    python src/test_review.py      # ghi docs/data/test-review.csv

Tiêu chí loại khỏi test (không đổi nhãn, chỉ loại):
  texture  : ảnh là texture/nền/tranh vẽ/đồ họa, không phải ảnh một vật thật
  scene    : cảnh phòng, cửa kính, kệ hàng... vật chính không phải món rác
  mixed    : vật làm từ nhiều vật liệu hoặc vật liệu không khớp nhãn
  package  : bao bì sản phẩm (khăn giấy còn bọc nilon, hộp kit...), không phải món rác
  reusable : đồ dùng nhiều lần (cốc sứ, cốc giữ nhiệt, đĩa sứ) bị gắn nhãn đồ dùng một lần
Ảnh TrashNet test: rà lưới ảnh, đa số đúng nhãn; loại 6 ảnh mơ hồ (ghi ở cuối danh sách).
prepare_data.py đọc file CSV này và bỏ các ảnh "exclude" khỏi dataset/cls/test SAU khi đã chia split.
"""
from __future__ import annotations

import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEST = ROOT / "dataset/cls/test"
OUT = ROOT / "docs/data/test-review.csv"

# (tiền tố tên file trong dataset/cls/test, lý do)
EXCLUDE = [
    # cardboard
    ("web_cardboard_0cbb6381", "scene"), ("web_cardboard_1b4d84cc", "mixed"), ("web_cardboard_24356586", "mixed"),
    ("web_cardboard_8cadfcf7", "mixed"), ("web_cardboard_6c6d5c21", "mixed"), ("web_cardboard_d1a093a6", "mixed"),
    ("web_cardboard_eb7502e9", "mixed"),
    # glass
    ("web_glass_1933995", "scene"), ("web_glass_209a2468", "mixed"), ("web_glass_3c039b88", "texture"),
    ("web_glass_7e8628a6", "texture"), ("web_glass_82c196a0", "mixed"), ("web_glass_89cc8f15", "scene"),
    ("web_glass_a60cab23", "texture"), ("web_glass_a6599ad3", "mixed"), ("web_glass_ae70c209", "scene"),
    ("web_glass_b3511499", "scene"), ("web_glass_b428b5e2", "scene"), ("web_glass_c911bf67", "scene"),
    ("web_glass_e364a10d", "texture"),
    # metal
    ("web_aluminium_2952c8c0", "texture"), ("web_aluminium_74c5ef57", "texture"), ("web_aluminium_913715e0", "texture"),
    ("web_aluminium_ec411e86", "texture"), ("web_aluminium_6a4c97b2", "mixed"),
    # paper
    ("web_paper_023904fb", "texture"), ("web_paper_2b0f85c3", "texture"), ("web_paper_31bc573b", "texture"),
    ("web_paper_3529be9f", "texture"), ("web_paper_269f1121", "mixed"), ("web_paper_3ef1a405", "texture"),
    ("web_paper_46854629", "texture"), ("web_paper_4d295406", "texture"), ("web_paper_4e7c810b", "texture"),
    ("web_paper_68a58ef5", "texture"), ("web_paper_7a97a1cb", "texture"), ("web_paper_9a1b8cdf", "texture"),
    ("web_paper_9be08e08", "texture"), ("web_paper_a39198a9", "texture"), ("web_paper_b08b3c0b", "texture"),
    ("web_paper_b71318aa", "texture"), ("web_paper_f4a71de8", "mixed"), ("web_paper_f59244cf", "texture"),
    ("web_paper_fc473520", "texture"),
    # plastic
    ("web_hard-plastic_07bade63", "scene"), ("web_hard-plastic_63f30850", "mixed"), ("web_hard-plastic_7c0ed40f", "mixed"),
    ("web_hard-plastic_a640e5c9", "mixed"), ("web_hard-plastic_ebdb5614", "mixed"),
    ("web_soft-plastics_42c405cd", "mixed"), ("web_soft-plastics_47095bed", "mixed"),
    ("web_soft-plastics_77ae8982", "mixed"), ("web_soft-plastics_7d346485", "package"),
    ("web_soft-plastics_886e177f", "mixed"), ("web_soft-plastics_8d0bdf77", "mixed"),
    ("web_soft-plastics_a4ae13a6", "mixed"), ("web_soft-plastics_d52b4928", "package"),
    ("web_soft-plastics_f8392419", "mixed"),
    # trash: disposable plates
    ("web_disposable-plates_1104e193", "reusable"), ("web_disposable-plates_215d2a04", "reusable"),
    ("web_disposable-plates_23f1e3a3", "reusable"), ("web_disposable-plates_26dc4c9c", "reusable"),
    ("web_disposable-plates_375c2645", "reusable"), ("web_disposable-plates_77d16ea4", "reusable"),
    ("web_disposable-plates_89e76d5c", "scene"),
    # trash: paper towel
    ("web_paper-towel_073ddb45", "scene"), ("web_paper-towel_0adbcc07", "scene"), ("web_paper-towel_2251b19e", "package"),
    ("web_paper-towel_289c36e7", "package"), ("web_paper-towel_28d3c811", "scene"), ("web_paper-towel_2efbd1ef", "package"),
    ("web_paper-towel_330dcb7b", "package"), ("web_paper-towel_34965759", "package"), ("web_paper-towel_39407a89", "package"),
    ("web_paper-towel_576f7627", "package"), ("web_paper-towel_a84ce983", "package"), ("web_paper-towel_a90d3009", "package"),
    ("web_paper-towel_a105aab0", "package"), ("web_paper-towel_abb00b78", "mixed"), ("web_paper-towel_92c4db7b", "mixed"),
    ("web_paper-towel_cf43d6a0", "package"), ("web_paper-towel_d596e5ab", "package"), ("web_paper-towel_df71b932", "package"),
    ("web_paper-towel_d7ba0512", "package"), ("web_paper-towel_e38a7ca8", "package"), ("web_paper-towel_fdd5223b", "package"),
    # trash: polystyrene
    ("web_polystyrene_4d130f1f", "scene"), ("web_polystyrene_8ded7ac7", "scene"), ("web_polystyrene_97e7b09f", "mixed"),
    ("web_polystyrene_d2d3a0e5", "mixed"), ("web_polystyrene_e98bd327", "mixed"), ("web_polystyrene_fc3de3df", "scene"),
    ("web_polystyrene_ffecb3bf", "package"),
    # trash: takeaway cups
    ("web_takeaway-cups_095b6f0b", "reusable"), ("web_takeaway-cups_13305f3a", "reusable"),
    ("web_takeaway-cups_30358436", "reusable"), ("web_takeaway-cups_6c5a4756", "reusable"),
    ("web_takeaway-cups_8a591295", "reusable"), ("web_takeaway-cups_95fbc2a8", "reusable"),
    ("web_takeaway-cups_9c84b4e0", "reusable"), ("web_takeaway-cups_d2791e85", "reusable"),
    ("web_takeaway-cups_6154e7f3", "mixed"), ("web_takeaway-cups_33aa4776", "mixed"),
    ("web_takeaway-cups_cc8977c2", "scene"),
    # TrashNet: so khớp cả đuôi .jpg để glass6 không khớp glass60
    ("glass6.jpg", "mixed"),        # trông như cốc nhựa xanh trong
    ("paper583.jpg", "mixed"),      # giấy dính bao bì nhựa
    ("paper587.jpg", "mixed"),      # vỏ kẹo nhựa đỏ
    ("paper590.jpg", "mixed"),      # màng nhựa trong là chủ yếu
    ("plastic459.jpg", "mixed"),    # túi snack nhiều lớp: TrashNet gắn khi plastic khi trash (vd. trash44)
    ("plastic460.jpg", "mixed"),    # như trên
]


def main() -> None:
    files = sorted(p for p in TEST.glob("*/*.jpg"))
    used = set()
    rows = []
    for p in files:
        reason = ""
        for prefix, why in EXCLUDE:
            if p.name.startswith(prefix):
                reason = why
                used.add(prefix)
                break
        src = "web" if p.name.startswith("web_") else "trashnet"
        rows.append([f"{p.parent.name}/{p.name}", src, p.parent.name, "exclude" if reason else "keep", reason])
    missing = [x for x, _ in EXCLUDE if x not in used]
    if missing:
        raise SystemExit(f"Tiền tố không khớp file nào: {missing}")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "source", "label", "decision", "reason"])
        w.writerows(rows)
    n_ex = sum(r[3] == "exclude" for r in rows)
    print(f"{len(rows)} ảnh test đã rà, loại {n_ex}, giữ {len(rows) - n_ex} -> {OUT}")


if __name__ == "__main__":
    main()
