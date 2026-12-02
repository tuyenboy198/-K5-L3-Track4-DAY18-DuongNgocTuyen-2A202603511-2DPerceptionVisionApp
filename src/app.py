"""Trợ lý phân loại rác tái chế · Gradio.

    python src/app.py            # mở http://127.0.0.1:7860
    python src/app.py --cli ảnh1.jpg ảnh2.jpg   # chạy không giao diện, in quyết định

Mỗi ảnh là MỘT món rác. App:
  1. chạy model phân loại vật liệu (models/final.pt);
  2. nếu confidence >= ngưỡng chọn trên val (models/conf.txt): báo túi cần bỏ + cách xử lý;
     nếu thấp hơn: cảnh báo "KIỂM TRA TAY" và không cộng vào túi nào;
  3. cộng dồn số món theo từng túi trong phiên, kèm số món phải kiểm tra tay.
"""
from __future__ import annotations

import sys as _sys
_sys.stdout.reconfigure(encoding="utf-8")

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import BINS, MODEL, VI_NAME, load_conf  # noqa: E402

BAGS = ["Giấy & bìa", "Nhựa", "Kim loại", "Thủy tinh", "Rác khác", "Kiểm tra tay"]
_model = None


def get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(str(MODEL))
    return _model


def decide(image, conf_thr: float) -> dict:
    """Trả về quyết định cho một ảnh (đường dẫn, PIL hoặc numpy RGB)."""
    if not isinstance(image, (str, Path)) and not hasattr(image, "convert"):
        from PIL import Image
        # Gradio trả numpy RGB; Ultralytics hiểu numpy là BGR (OpenCV) nên chuyển sang PIL (RGB)
        image = Image.fromarray(image).convert("RGB")
    r = get_model().predict(image, imgsz=224, verbose=False)[0]
    probs = r.probs.data.cpu().numpy()
    names = r.names
    order = probs.argsort()[::-1]
    top = names[int(order[0])]
    conf = float(probs[order[0]])
    ranking = {VI_NAME[names[int(i)]]: float(probs[i]) for i in order}
    if conf >= conf_thr:
        group, bag, tip = BINS[top]
        return {"auto": True, "cls": top, "conf": conf, "bag": bag, "group": group, "tip": tip, "ranking": ranking}
    second = names[int(order[1])]
    return {"auto": False, "cls": top, "conf": conf, "bag": "Kiểm tra tay", "group": "",
            "tip": f"Model phân vân giữa {VI_NAME[top]} ({conf:.0%}) và {VI_NAME[second]} "
                   f"({float(probs[order[1]]):.0%}). Hãy tự xem vật liệu trước khi bỏ.",
            "ranking": ranking}


def message(d: dict, thr: float) -> str:
    if d["auto"]:
        return (f"### ✅ Bỏ vào túi **{d['bag']}** (nhóm {d['group']})\n"
                f"Vật liệu: **{VI_NAME[d['cls']]}** · độ tin cậy {d['conf']:.0%} (ngưỡng {thr:.0%})\n\n{d['tip']}")
    return f"### ⚠️ KIỂM TRA TAY\nĐộ tin cậy {d['conf']:.0%} < ngưỡng {thr:.0%}. {d['tip']}"


def tally_table(tally: Counter) -> list[list]:
    return [[b, tally.get(b, 0)] for b in BAGS] + [["Tổng số món", sum(tally.values())]]


def build_ui():
    import gradio as gr

    default_thr = load_conf()

    def run(image, thr, tally):
        tally = Counter(tally or {})
        if image is None:
            return "Hãy tải ảnh hoặc chụp bằng webcam.", {}, tally_table(tally), dict(tally)
        d = decide(image, thr)
        tally[d["bag"]] += 1
        return message(d, thr), d["ranking"], tally_table(tally), dict(tally)

    def reset():
        return tally_table(Counter()), {}

    with gr.Blocks(title="Trợ lý phân loại rác") as ui:
        gr.Markdown("# ♻️ Trợ lý phân loại rác tái chế\nChụp **một món rác** mỗi lần. App báo túi cần bỏ; "
                    "nếu không đủ chắc, app yêu cầu kiểm tra tay thay vì đoán.")
        tally_state = gr.State({})
        with gr.Row():
            with gr.Column():
                img = gr.Image(sources=["upload", "webcam", "clipboard"], type="numpy", label="Ảnh món rác")
                thr = gr.Slider(0.3, 0.99, value=default_thr, step=0.01,
                                label=f"Ngưỡng tự quyết (mặc định {default_thr:.2f}, chọn trên val)")
                btn = gr.Button("Phân loại", variant="primary")
            with gr.Column():
                out = gr.Markdown()
                probs = gr.Label(num_top_classes=3, label="Xác suất theo vật liệu")
                table = gr.Dataframe(headers=["Túi", "Số món"], value=tally_table(Counter()),
                                     label="Đã phân loại trong phiên", interactive=False)
                clear = gr.Button("Bắt đầu phiên mới")
        examples = sorted((Path(__file__).resolve().parents[1] / "docs/demo/examples").glob("*.jpg"))
        if examples:
            gr.Examples([[str(p)] for p in examples], inputs=[img])
        btn.click(run, [img, thr, tally_state], [out, probs, table, tally_state])
        clear.click(reset, None, [table, tally_state])
    return ui


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", nargs="*", help="đường dẫn ảnh; bỏ trống để mở web")
    ap.add_argument("--share", action="store_true", help="tạo link Gradio công khai tạm thời")
    a = ap.parse_args()
    if a.cli:
        thr = load_conf()
        tally = Counter()
        for p in a.cli:
            d = decide(p, thr)
            tally[d["bag"]] += 1
            state = "TỰ QUYẾT" if d["auto"] else "KIỂM TRA TAY"
            print(f"{p}: {state} · {VI_NAME[d['cls']]} {d['conf']:.2f} -> túi {d['bag']}")
        print("Tổng theo túi:", dict(tally))
        return
    build_ui().launch(share=a.share)


if __name__ == "__main__":
    main()
