# Trợ lý phân loại rác tái chế

Dương Ngọc Tuyên · 2A202603511 · bài cá nhân · K5 · L3 · Track 4 · Day 18

![Demo app](docs/demo/demo.gif)

## 1. Ý tưởng

**Người dùng:** người trong một hộ gia đình hoặc ký túc xá đang đứng trước các túi rác. Từ năm 2025, các hộ phải tách rác theo Luật Bảo vệ môi trường 2020 (Điều 75) thành ba nhóm: rác tái chế, rác thực phẩm và rác khác. Cơ sở thu mua phế liệu lại chia tiếp rác tái chế theo vật liệu.

**Cách dùng:** người dùng chụp **một món rác**, app trả lời nên bỏ vào túi nào (Giấy & bìa / Nhựa / Kim loại / Thủy tinh / Rác khác) và kèm một mẹo xử lý ngắn. Khi model không đủ chắc, app hiện **KIỂM TRA TAY** thay vì đoán. Lý do: một món bỏ nhầm làm bẩn cả túi tái chế, còn tự kiểm tra lại chỉ tốn vài giây. App cũng đếm số món đã phân loại theo từng túi trong phiên.

**Con số cho biết app dùng được** (đo trên test ảnh thật, model chưa thấy):

- accuracy trên những ảnh app tự quyết **≥ 0.95**. Ngưỡng tự quyết được chọn trên val theo đúng tiêu chí này;
- trong đó app tự quyết **≥ 70%** số ảnh. Nếu thấp hơn, người dùng phải tự kiểm tra quá nhiều và app vô dụng;
- top-1 accuracy (không dùng ngưỡng) ≥ 0.80, dùng để so model.

## 2. Dữ liệu (data card)

| | TrashNet | Ảnh web viola77 | Ảnh ghép nền (tự sinh) |
|---|---|---|---|
| Nguồn | [garythung/trashnet](https://huggingface.co/datasets/garythung/trashnet), bản `dataset-resized.zip` | [viola77data/recycling-dataset](https://huggingface.co/datasets/viola77data/recycling-dataset), file parquet | `src/prepare_data.py` sinh từ ảnh TrashNet |
| Ảnh | 2.527 ảnh, 6 lớp, chụp trên nền posterboard trắng | 3.107 ảnh, 11 lớp, scrape từ DuckDuckGo, nền đa dạng | 1.420 train, 295 val, 298 test |
| License | MIT | Apache-2.0 cho dataset. Bản quyền từng ảnh thuộc chủ ảnh gốc, nên repo **không** chứa lại ảnh web trừ vài thumbnail lỗi ở mục 4 | Như ảnh TrashNet gốc |
| Riêng tư | Không có người | Một số ảnh quảng cáo có người mẫu, không có người lạ | — |

**Phần tôi tự làm** (toàn bộ nằm trong `src/prepare_data.py` và `src/test_review.py`, chạy lại ra cùng kết quả vì seed cố định):

1. **Gán lại nhãn** 11 lớp viola77 về 6 lớp của app, theo cách thu gom rác ở Việt Nam:
   - aluminium → metal;
   - hard plastic và soft plastics → plastic;
   - cardboard, glass, paper giữ nguyên;
   - paper towel, disposable plates, takeaway cups, polystyrene → **trash**: khăn giấy bẩn, đĩa dính thức ăn, cốc giấy tráng nhựa và xốp thường không được cơ sở thu mua nhận;
   - **batteries bị loại (297 ảnh)**, vì pin là rác nguy hại cần thu gom riêng và nằm ngoài phạm vi app.
2. **Tuyển chọn:**
   - bỏ 177 ảnh trùng hệt (cùng pHash, cùng lớp), chủ yếu ảnh web scrape lặp lại;
   - bỏ 16 ảnh trùng nhau nhưng mang hai nhãn khác nhau.

   Còn lại **5.144 ảnh**. Số liệu chi tiết ở [`docs/data/curation-summary.txt`](docs/data/curation-summary.txt); mỗi ảnh một dòng (nguồn, lớp gốc, lớp mới, nhóm, split, lý do loại) ở [`docs/data/splits.csv`](docs/data/splits.csv).
3. **Ảnh ghép nền:** dùng GrabCut (OpenCV) tách vật khỏi nền trắng của TrashNet, rồi dán lên 5 kiểu nền sinh bằng code (vân gỗ, gạch lát, vải sọc, gradient ánh đèn, bê tông). Mỗi ảnh được xoay, thu phóng, thêm bóng đổ và đổi độ sáng. 506 ảnh không tách được vật (mask quá nhỏ hoặc quá lớn) bị bỏ qua, không ghép. Mục đích là để model không học "nền trắng = rác". Ảnh ghép sinh từ ảnh val/test chỉ dùng để đo, không dùng để train.

   ![Mẫu ảnh ghép nền](docs/data/composite-samples.jpg)
4. **Rà từng ảnh test:** tôi rà 804 ảnh test bằng mắt trên lưới ảnh do `src/contact_sheet.py` vẽ; việc rà có trợ lý AI hỗ trợ đọc từng lưới. Kết quả ghi ở [`docs/data/test-review.csv`](docs/data/test-review.csv), mỗi ảnh có quyết định và lý do. Không ảnh nào bị đổi nhãn. 110 ảnh bị **loại**:

   | Lý do loại | Số ảnh | Ví dụ |
   |---|---:|---|
   | texture | 25 | nền giấy cũ, cuộn giấy da vẽ vector |
   | mixed | 36 | ván gỗ gắn nhãn paper, cốc giữ nhiệt |
   | package | 19 | khăn giấy còn bọc nilon |
   | scene | 16 | phòng tắm kính |
   | reusable | 14 | cốc sứ gắn nhãn takeaway cups |

   Trong 6 ảnh TrashNet bị loại có túi snack nhiều lớp: chính TrashNet gắn loại túi này lúc là plastic, lúc là trash. Việc loại diễn ra **sau** khi chia split nên không ảnh hưởng cách chia.

**Chia train/val/test theo nguồn, không chia ngẫu nhiên theo ảnh:**

- **TrashNet:** ảnh được chụp liên tiếp từng đợt. Mỗi khối 10 ảnh liên tiếp trong một lớp được coi là một "buổi chụp" và luôn nằm chung một split. Lý do: các ảnh liền nhau thường là cùng một vật chụp ở góc khác.
- **Gần trùng:** ảnh có khoảng cách pHash ≤ 6 (80 cặp, tính trên mọi lớp và mọi nguồn) được gộp vào cùng nhóm.
- **Cách chia:** nhóm được chia 70/15/15, phân tầng theo (nguồn, lớp). Kết quả là 1.901 / 450 / 454 nhóm, **không nhóm nào nằm ở hai split**.

| split | cardboard | glass | metal | paper | plastic | trash | tổng ảnh thật | + ảnh ghép |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 453 | 541 | 442 | 572 | 708 | 825 | 3.541 | 1.420 |
| val | 104 | 125 | 114 | 131 | 143 | 182 | 799 | 295 |
| test (sau rà) | 99 | 104 | 109 | 109 | 136 | 137 | 694 | 294 |

**Giới hạn của dữ liệu:**

- Nhãn train/val của ảnh web **chưa được rà**, nên còn nhiễu (texture, ảnh sản phẩm công nghiệp).
- Không có ảnh nào chụp ở Việt Nam.

## 3. Model và train

- **Bài toán:** phân loại ảnh 6 lớp. Mỗi ảnh là một món rác, nên không cần detection.
- **Model:** fine-tune `yolo26s-cls` (Ultralytics 8.4.225, 6,7 triệu tham số, pretrained ImageNet).
- **Lý do chọn:** train nhanh trên GPU laptop 4 GB, chạy CPU khoảng 20 ms/ảnh nên app không cần GPU.
- **Cấu hình:**
  - imgsz 224, 30 epoch, batch 32, AdamW lr 0.001 (Ultralytics tự chọn), seed 0, deterministic;
  - augmentation: lật ngang và lật dọc (rác chụp từ trên xuống không có chiều), HSV, random erasing 0.3.
- **Chọn checkpoint:** lấy epoch có top-1 tốt nhất trên **val** (`best.pt` của Ultralytics).
- **Nơi train:** laptop RTX 3050 Laptop 4 GB, mất 19 phút.
- **Log:**
  - [`docs/train-log.csv`](docs/train-log.csv) (model chốt);
  - toàn bộ các lượt chạy trong [`docs/train-logs/`](docs/train-logs/), kèm `*-args.yaml` là cấu hình đầy đủ;
  - trọng số đã chốt: [`models/final.pt`](models/final.pt) (11 MB).

**Chọn ngưỡng trên val** (`src/select_threshold.py`):

- **Quy tắc:** quét ngưỡng confidence từ 0.30 đến 0.99 trên val (799 ảnh thật + 295 ảnh ghép), lấy **ngưỡng thấp nhất** mà accuracy trên ảnh tự quyết ≥ 0.95.
- **Kết quả:** ngưỡng **0.96**, lưu ở [`models/conf.txt`](models/conf.txt). Trên val, app tự quyết 74% ảnh với accuracy 0.952 trên các ảnh đó.
- **Log:** [`docs/val-metrics.txt`](docs/val-metrics.txt) và bảng quét [`docs/val-threshold-sweep.csv`](docs/val-threshold-sweep.csv).

## 4. Đo trung thực

Kết quả test: Accuracy = 0.8617

Đo **một lượt** sau khi đã chốt model (`models/final.pt`) và ngưỡng 0.96 trên val. Lệnh đo là `python src/evaluate_test.py`, log ở [`docs/test-metrics.txt`](docs/test-metrics.txt), dự đoán từng ảnh ở [`docs/test-predictions.csv`](docs/test-predictions.csv).

| Tập test | Ảnh | Top-1 accuracy | Tỉ lệ tự quyết (ngưỡng 0.96) | Accuracy trên ảnh tự quyết |
|---|---:|---:|---:|---:|
| **Ảnh thật (TrashNet + web)** | **694** | **0.862** | **0.807** | **0.957** |
| TrashNet, nền trắng | 377 | 0.934 | 0.905 | 0.982 |
| Web viola77, nền thật | 317 | 0.776 | 0.691 | 0.918 |
| Ảnh ghép nền từ TrashNet test | 294 | 0.850 | 0.748 | 0.946 |

So với mục tiêu ở mục 1:

- **Đạt trên ảnh thật gộp:** accuracy trên ảnh tự quyết 0.957 ≥ 0.95, tỉ lệ tự quyết 0.807 ≥ 0.70, top-1 0.862 ≥ 0.80.
- **Chưa đạt trên ảnh web nền thật:** accuracy trên ảnh tự quyết chỉ 0.918. Ảnh web giống ảnh người dùng sẽ chụp hơn, nên đây là con số cần nhìn khi hình dung app chạy ngoài đời.

Lớp yếu nhất là trash và plastic (precision 0.79 và 0.86): 12 ảnh plastic bị đoán là trash. Trên ảnh thật có 96 ảnh sai: 72 ảnh được ngưỡng chặn lại thành "kiểm tra tay", 24 ảnh sai mà app vẫn tự quyết.

**Phân tích lỗi.** Ảnh lỗi được xếp theo độ tự tin giảm dần, vì lỗi tự tin là nguy hiểm nhất với app (vượt ngưỡng nên không bị chặn). 20 lỗi đầu nằm ở [`docs/errors/`](docs/errors/), toàn bộ ở `docs/test-predictions.csv`.

![16 lỗi tự tin nhất](docs/errors/overview-top16.jpg)

1. **Nhựa trong suốt bị nhận thành thủy tinh.** Ví dụ: cốc nhựa trong → glass, conf 1.00, app tự quyết sai.

   ![nhựa trong → thủy tinh](docs/errors/000_web_plastic_as_glass.jpg)

   Nhựa trong và thủy tinh trong gần như giống hệt trên ảnh. TrashNet glass lại có rất nhiều hũ và chai thủy tinh trong. Hướng sửa: thêm ảnh cốc và hộp nhựa trong vào train. App có thể hỏi thêm "món này có bóp méo được không?" khi top-2 là glass/plastic.
2. **Bề mặt in hoặc tráng kim loại bị nhận thành giấy.** Ví dụ: túi snack tráng kim (TrashNet `trash47`) → paper 1.00, phong bì bóng khí (`plastic455`) → paper 1.00.

   ![túi snack → giấy](docs/errors/013_tn_trash_as_paper.jpg) ![phong bì bóng khí → giấy](docs/errors/003_tn_plastic_as_paper.jpg)

   Model dựa nhiều vào chữ in và màu trắng phẳng, vốn là đặc trưng của lớp paper (tờ rơi, phong bì). Túi snack còn mơ hồ ngay trong nhãn gốc của TrashNet: tôi đã thấy loại túi này được gắn cả plastic lẫn trash, nên tôi loại `plastic459`/`plastic460` khỏi test. Hướng sửa: viết định nghĩa nhãn rõ ràng cho bao bì nhiều lớp (theo quy định Việt Nam là rác khác), rồi gán lại nhãn cho train.
3. **Lỗi do pipeline ảnh ghép của chính tôi.** Ví dụ: `plastic455_bg0`: GrabCut chỉ giữ lại một mảnh viền của phong bì, phần còn lại là nền gạch, và model đoán paper.

   ![mask cắt mất vật](docs/errors/006_bg_plastic_as_paper.jpg)

   Đây không hẳn là lỗi model mà là lỗi của bộ sinh dữ liệu. Vì vậy con số trên tập ảnh ghép (0.850) có lẫn lỗi tách nền, không thuần là khả năng của model. Hướng sửa: lọc mask bằng tỉ lệ diện tích so với bounding box, hoặc dùng SAM để tách vật.
4. **Ảnh web nằm ngoài phạm vi app.** Ví dụ: cuộn nhôm công nghiệp → trash, mảnh thủy tinh vụn trang trí → paper.

   ![cuộn nhôm → rác khác](docs/errors/010_web_metal_as_trash.jpg) ![thủy tinh vụn → giấy](docs/errors/001_web_glass_as_paper.jpg)

   viola77 lấy nhãn từ từ khóa tìm kiếm, nên nhiều ảnh là nguyên liệu hoặc sản phẩm chứ không phải rác gia dụng. Khi rà test, tôi chỉ loại ảnh sai rõ ràng (texture, cảnh, vật liệu lẫn), còn ảnh nguyên liệu thật thì giữ. Hướng sửa: tự chụp ảnh rác thật tại nhà để làm test ngoài miền.
5. **Hũ thủy tinh chụp từ trên xuống** (`glass309`) → metal 1.00. Miệng hũ phản chiếu đèn trông giống đáy lon.

   ![hũ thủy tinh → kim loại](docs/errors/005_tn_glass_as_metal.jpg)

**Giới hạn của phép đo:**

- Không có ảnh nào do tôi tự chụp, và không có ảnh từ Việt Nam.
- Test web có nhãn theo từ khóa tìm kiếm. Tôi đã rà và loại 110 ảnh, nhưng phần còn lại vẫn có thể có ảnh mơ hồ.
- Lớp trash của TrashNet test chỉ có 20 ảnh, nên các chỉ số theo lớp có sai số lớn.
- Test ảnh ghép dùng cùng bộ sinh nền với train: nền có cùng phân phối, chỉ khác vật. Vì vậy tập này đo khả năng bỏ qua nền dễ hơn ngoài đời.

## 5. App

[`src/app.py`](src/app.py), giao diện web Gradio, mở bằng `python src/app.py` tại http://127.0.0.1:7860. Có thể thêm `--share` để tạo link công khai tạm thời, hoặc dùng chế độ dòng lệnh `--cli ảnh1.jpg ảnh2.jpg`.

Các bước app xử lý mỗi món rác:

1. Người dùng tải ảnh, chụp webcam hoặc dán ảnh. Mỗi lần **một món**.
2. Model trả xác suất 6 vật liệu. Nếu xác suất cao nhất ≥ ngưỡng (đọc từ `models/conf.txt`, mặc định 0.96; có thanh trượt để chỉnh), app báo **túi cần bỏ**, nhóm theo luật (Tái chế / Rác thải khác) và mẹo xử lý (ví dụ "gấp phẳng hộp, bỏ băng keo").
3. Nếu thấp hơn ngưỡng, app hiện **⚠️ KIỂM TRA TAY** kèm hai vật liệu model đang phân vân, và không cộng món đó vào túi nào.
4. App **đếm** số món theo từng túi (Giấy & bìa, Nhựa, Kim loại, Thủy tinh, Rác khác, Kiểm tra tay) trong phiên, kèm nút "Bắt đầu phiên mới".

Demo: docs/demo/demo.gif

- **Nội dung:** 12 món chạy qua đúng hàm `decide()` và logic đếm của app, gồm 2 món bị chuyển sang "kiểm tra tay". Ở món 4 (`metal84_bg0`), model đoán sai thành giấy với 92%, nhưng ngưỡng 0.96 đã chặn lại.
- **Từng khung hình:** [`docs/demo/frames/`](docs/demo/frames/). Ảnh ví dụ hiện trong app nằm ở [`docs/demo/examples/`](docs/demo/examples/), tất cả là ảnh TrashNet test (MIT) và ảnh ghép của chúng.
- **Tạo lại demo:** `python src/make_demo.py`.

## 6. Thử nghiệm thêm (tuỳ chọn)

Mỗi lần chỉ đổi một thứ. Các cấu hình được so trên cùng val; chỉ model đã chốt được đo test. Log ở `docs/train-logs/<tag>.csv`, kết quả val ở `docs/val-metrics-<tag>.txt`.

| tag | đổi gì | val top-1 ảnh thật | val top-1 ảnh ghép | ngưỡng chọn trên val | tự quyết trên val gộp (accuracy ảnh tự quyết) | CPU ms/ảnh | test |
|---|---|---:|---:|---:|---:|---:|---|
| `s_nobg` | yolo26s, **không** ảnh ghép nền | 0.846 | **0.519** | 0.99 | 0.569 (0.921, không đạt 0.95 ở ngưỡng nào) | 20 | — |
| `n_bg` | yolo26**n** + ảnh ghép | 0.824 | 0.814 | 0.99 | 0.578 (0.956) | 12 | — |
| **`s_bg` (chốt)** | yolo26s + ảnh ghép | 0.839 | **0.834** | 0.96 | **0.740** (0.952) | 20 | 0.862 |

**Ảnh ghép nền là thay đổi quan trọng nhất.**

- **Ảnh thật:** không có ảnh ghép, top-1 trên val ảnh thật gần như không đổi (0.846 so với 0.839).
- **Ảnh ghép:** top-1 trên val ảnh ghép tụt từ 0.834 xuống 0.519. Model học cả nền trắng của TrashNet: đặt cùng vật lên nền khác là đoán sai.
- **Ngưỡng:** ngưỡng 0.99 cũng không đạt mục tiêu 0.95, nên app không đạt yêu cầu.

**Chọn s thay vì n:** ở cùng mục tiêu 0.95, s tự quyết được 74% ảnh val, n chỉ 58%. s chậm hơn (20 so với 12 ms/ảnh trên CPU), nhưng app chụp từng món nên không cần nhanh hơn.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng khi:**

- **Ảnh có nhiều món.** Model chỉ phân loại một nhãn cho cả ảnh.
- **Rác bẩn, ướt, dính thức ăn.** Kiểu ảnh này hầu như không có trong dữ liệu.
- **Đồ nhựa trong suốt** (nhầm với thủy tinh) và **bao bì nhiều lớp** (túi snack, hộp sữa giấy tráng nhôm). Hộp sữa giấy hoàn toàn không có trong dữ liệu.
- **Rác thực phẩm và pin.** App không có hai lớp này. Một vỏ chuối sẽ bị ép vào một trong 6 lớp; ngưỡng chỉ giảm được một phần rủi ro này, không loại bỏ được.
- **Ảnh chụp tối, mờ** hoặc cảnh trong nhà Việt Nam (gạch hoa, sàn xi măng): khác cả nền trắng TrashNet lẫn ảnh sản phẩm trên web.

**Nếu có thêm một tuần:**

1. Tự chụp 300–500 ảnh rác thật tại nhà và ký túc xá, qua nhiều buổi và nhiều địa điểm. Dành nguyên một địa điểm làm test ngoài miền.
2. Thêm lớp "rác thực phẩm", "pin / rác nguy hại" và lớp "không phải rác" để từ chối ảnh lạ.
3. Rà và làm sạch nhãn train/val của ảnh web. Dùng confidence của model hiện tại để tìm ảnh nghi sai nhãn.
4. Thay GrabCut bằng SAM để ảnh ghép không mất vật.
5. Export ONNX/TFLite để chạy app trên điện thoại.

## 8. Cách chạy lại

Chạy mọi lệnh từ gốc repo, với Python 3.10 trở lên. Trên Windows, nên tạo môi trường ở đường dẫn ngắn như trong [README](README.md#môi-trường-python-trên-windows), rồi thay `python` bằng `& $LabPython`.

**1. Cài đặt.** Chọn bản torch theo máy (ví dụ CUDA 12.1; máy chỉ có CPU thì bỏ `--index-url`):

```sh
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
python -m pip install -r requirements.txt
```

**2. Chỉ chạy app với model đã chốt** (đã có `models/final.pt` và `models/conf.txt` trong repo):

```sh
python src/app.py                     # mở http://127.0.0.1:7860
python src/app.py --cli docs/demo/examples/02_metal130.jpg
```

**3. Tải dữ liệu** (khoảng 130 MB) vào `data/raw/`. Thư mục này bị Git bỏ qua:

```sh
mkdir -p data/raw/viola77
curl -L -o data/raw/dataset-resized.zip https://huggingface.co/datasets/garythung/trashnet/resolve/main/dataset-resized.zip
cd data/raw && unzip -q dataset-resized.zip && rm -rf __MACOSX && cd ../..
curl -L -o data/raw/viola77/train-0.parquet https://huggingface.co/api/datasets/viola77data/recycling-dataset/parquet/default/train/0.parquet
```

**4. Chuẩn bị dữ liệu, train, chọn ngưỡng, đo test:**

```sh
python src/prepare_data.py            # ~8 phút; tạo dataset/cls, dataset/cls_bg, dataset/cls_nobg, docs/data/*
python src/test_review.py             # ghi docs/data/test-review.csv (danh sách ảnh test bị loại)
python src/train.py --name s_bg       # ~19 phút trên RTX 3050; ra models/s_bg.pt, docs/train-logs/s_bg.csv
cp models/s_bg.pt models/final.pt && cp docs/train-logs/s_bg.csv docs/train-log.csv
python src/select_threshold.py        # đo val, ghi models/conf.txt và docs/val-metrics.txt
python src/evaluate_test.py           # đo test một lượt: docs/test-metrics.txt, docs/errors/
python src/make_demo.py               # docs/demo/demo.gif
```

**5. Thí nghiệm ở mục 6:**

```sh
python src/train.py --name s_nobg --data dataset/cls_nobg
python src/train.py --name n_bg --weights yolo26n-cls.pt
python src/select_threshold.py --model models/s_nobg.pt --tag s_nobg --no-write
python src/select_threshold.py --model models/n_bg.pt --tag n_bg --no-write
```

Rà nhãn bằng mắt: `python src/contact_sheet.py dataset/cls/test --out docs/data/review` vẽ lưới ảnh test kèm nhãn.

**Ghi chú:**

- Huấn luyện trên GPU có thể khác vài phần nghìn giữa các máy, dù đã đặt `seed=0, deterministic=True`.
- Số liệu trong báo cáo lấy từ các file log đã commit trong `docs/`.
