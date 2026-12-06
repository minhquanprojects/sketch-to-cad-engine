# Sketch2CAD-Engine

Chuyển ảnh chụp bản phác thảo kỹ thuật vẽ tay thành bản vẽ 2D chuẩn hóa (PNG 300 DPI và PDF vector) bằng Python và OpenCV.

> **Trạng thái: Alpha.** Đã chạy được trên ảnh giả lập; chưa được kiểm thử với ảnh chụp thật.

## Tính năng

- Nhận diện đoạn thẳng, hình chữ nhật, hình tròn
- Phát hiện bằng YOLOv8 ONNX, tinh chỉnh contour/đo đạc bằng OpenCV
- Chuẩn hóa hình học: nắn đường lệch dưới 10° về ngang/dọc, làm vuông góc hình chữ nhật
- Đường kích thước tương đối, nét tâm cho đường tròn
- Khung viền và khung tên kỹ thuật
- Lõi xử lý độc lập với CLI, dễ bọc bằng FastAPI hoặc Flask

## Cài đặt

Yêu cầu Python 3.10 trở lên (mục tiêu CI: 3.10 và 3.11). Chạy tại thư mục gốc của dự án:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Hoặc chỉ cài thư viện, không cài package:

```bash
pip install -r requirements.txt
```

## Cách dùng CLI

```bash
python -m sketch2cad.cli --input sketch.jpg --output_dir ./out --title "Ban ve 01"
```

Cũng có thể gọi `python -m sketch2cad.main` hoặc lệnh `sketch2cad` (sau khi `pip install -e .`). Kết quả là `<tên ảnh>.png` và `<tên ảnh>.pdf` khổ A4.

Dùng như thư viện:

```python
from sketch2cad.processor import detect_file
from sketch2cad.renderer import render

drawing = detect_file("sketch.jpg")
png, pdf = render(drawing, "out", title="Ban ve 01")
```

Mặc định, `detect_file` dùng `models/best.onnx` nếu có; nếu không, lõi tự
chuyển về bộ nhận diện OpenCV hiện tại. Có thể chỉ định model khác bằng
`detect_file("sketch.jpg", model_path="path/to/model.onnx")`.

| Tham số        | Ý nghĩa                          |
|----------------|----------------------------------|
| `--input`      | Đường dẫn ảnh phác thảo          |
| `--output_dir` | Thư mục chứa file PNG và PDF     |
| `--title`      | Tên bản vẽ ghi trong khung tên   |

## Kiến trúc hệ thống

```text
 ảnh phác thảo
      │
      ▼
 processor.py  YOLOv8 ONNX → ROI/contour OpenCV → tinh chỉnh → snapping
      │
      ▼
 models.py     TechnicalDrawing (Pydantic)
      │
      ▼
 renderer.py   Matplotlib → PNG + PDF

 main.py (và web API sau này) chỉ gọi vào lõi, không chứa logic xử lý.
```

Nguyên tắc thiết kế:

1. Phần lõi (`models`, `processor`, `renderer`) không phụ thuộc `cli`.
2. Lõi không `print` hay thoát tiến trình; lỗi được báo bằng exception.
3. `TechnicalDrawing` là hợp đồng dữ liệu duy nhất giữa nhận diện và xuất bản vẽ.

## Cấu trúc thư mục

```text
Sketch2CAD-Engine/
├── .github/workflows/test.yml
├── examples/
├── src/sketch2cad/
│   ├── __init__.py
│   ├── py.typed
│   ├── models.py         # Mô hình Pydantic
│   ├── processor.py      # Nhận diện và snapping
│   ├── renderer.py       # Xuất PNG/PDF
│   ├── main.py           # CLI
│   └── cli.py            # Tên gọi khác của main.py
├── tests/test_pipeline.py
├── .gitignore
├── LICENSE
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Phát triển

```bash
pytest
```

Mã nguồn tuân theo PEP 8, có type hints và docstring đầy đủ.

## Giới hạn

- Chưa nắn phối cảnh: hãy chụp vuông góc với mặt giấy.
- Chữ và số viết tay không được nhận dạng, có thể bị hiểu nhầm thành nét vẽ.
- Các hình chồng hoặc cắt nhau (ví dụ đường tâm vẽ tay xuyên qua hình tròn) dễ bị nhận sai.
- Chưa hỗ trợ cung tròn, elip, nét đứt vẽ tay; đầu các đoạn thẳng nối nhau có thể không khít.
- Kích thước ghi trên bản vẽ là tương đối (theo pixel), không phải kích thước thực.
- Không dùng thay cho bản vẽ chế tạo đã được kiểm duyệt.

## Giấy phép

[MIT](LICENSE)
