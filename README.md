# Hướng Dẫn Chạy Dự Án Dự Báo Rủi Ro Thanh Khoản (Liquidity Risk Prediction)

Tài liệu này hướng dẫn cách thiết lập và chạy toàn bộ quy trình (pipeline) của dự án, từ chuẩn bị dữ liệu đến huấn luyện mô hình.

## 1. Cấu Trúc Dự Án

*   **code/**: Chứa mã nguồn (notebooks `.ipynb` và scripts `.py`).
    *   `Prog_I_Building_Dataset_From_Collected_Data.py`: Giai đoạn 1 - Chuẩn bị dữ liệu.
    *   `Prog_II_Factor_Analysis_and_Feature_Selection.py`: Giai đoạn 2 - Phân tích nhân tố.
    *   `Prog_III_Model_Building_and_Evaluation.py`: Giai đoạn 3 - Huấn luyện mô hình.
    *   `requirements.txt`: Các thư viện cần thiết.
*   **data/**: Chứa dữ liệu đầu vào và kết quả.
    *   `data/results/`: Nơi lưu kết quả mô hình.
*   **run_pipeline.sh**: Script tự động chạy toàn bộ quy trình.

## 2. Thiết Lập Môi Trường (Prerequisites)

Dự án yêu cầu **Python 3.8+**. Đảm bảo bạn đã cài đặt Python.

### Bước 1: Kích hoạt môi trường ảo (Virtual Environment)
Môi trường ảo giúp quản lý các thư viện riêng biệt cho dự án.

```bash
# Tại thư mục gốc của dự án:
source code/venv/bin/activate
```

*(Lưu ý: Nếu bạn chưa có thư mục `venv`, script chạy tự động sẽ hướng dẫn, nhưng trong dự án này đã có sẵn `code/venv`)*

### Bước 2: Cài đặt thư viện
Nếu bạn mới bắt đầu hoặc gặp lỗi thiếu thư viện:

```bash
pip install -r code/requirements.txt
```

## 3. Cách Chạy Dự Án (Tự Động)

Cách đơn giản nhất là sử dụng script `run_pipeline.sh`. Script này sẽ kích hoạt môi trường ảo và chạy lần lượt 3 chương trình theo đúng thứ tự.

1.  Mở Terminal tại thư mục gốc của dự án.
2.  Chạy lệnh:

```bash
./run_pipeline.sh
```

Quá trình này sẽ mất một khoảng thời gian để huấn luyện mô hình. Khi hoàn tất, bạn sẽ thấy thông báo "Pipeline Finished Successfully!".

## 4. Cách Chạy Dự Án (Thủ Công)

Bạn có thể chạy từng file riêng lẻ nếu muốn kiểm tra từng bước.

### Cách 1: Chạy bằng Python Script (.py)

Đảm bảo bạn đang ở thư mục `code/`:

```bash
cd code
source venv/bin/activate
```

1.  **Chạy Data Simulation (nếu cần):**
    ```bash
    python reverse_engineer_data.py
    ```

2.  **Chạy Giai đoạn 1 (Data Prep):**
    ```bash
    python Prog_I_Building_Dataset_From_Collected_Data.py
    ```

3.  **Chạy Giai đoạn 2 (Feature Selection):**
    ```bash
    python Prog_II_Factor_Analysis_and_Feature_Selection.py
    ```

4.  **Chạy Giai đoạn 3 (Modeling):**
    ```bash
    python Prog_III_Model_Building_and_Evaluation.py
    ```

### Cách 2: Chạy bằng Jupyter Notebook (.ipynb)

1.  Mở VS Code hoặc Jupyter Lab.
2.  Mở từng file notebook (`.ipynb`).
3.  Chọn kernel là môi trường ảo (`venv`) đã tạo.
4.  Nhấn nút **Run All**.

## 5. Khắc Phục Sự Cố

*   **Lỗi thiếu thư viện**: Chạy lại `pip install -r requirements.txt`.
*   **Lỗi đường dẫn (FileNotFound)**: Đảm bảo bạn đang chạy lệnh từ thư mục `code/` nếu chạy thủ công, hoặc từ thư mục gốc nếu dùng `run_pipeline.sh`.
*   **Lỗi `UsageError: Line magic function %%time not found`**: Đã được sửa. Hãy đảm bảo bạn đang dùng phiên bản mới nhất của notebook/script.
