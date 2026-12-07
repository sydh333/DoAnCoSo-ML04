# ML04 – Mushroom Classification

## 1. Mục tiêu
Phân lớp dữ liệu Mushroom dạng danh mục thành `edible` và `poisonous`, so sánh Categorical Naive Bayes với Decision Tree.

## 2. Cài đặt
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## 3. Huấn luyện và đánh giá
```bash
python train.py
```
Lần chạy đầu cần Internet để tải dữ liệu qua `ucimlrepo`. Chương trình lưu `data/mushroom.csv`, hai mô hình trong `models/`, và biểu đồ/chỉ số trong `figures/`.

## 4. Chạy giao diện demo
```bash
streamlit run app.py
```

## 5. Phương pháp tiền xử lý
- Giữ nguyên 22 thuộc tính danh mục.
- Thay ký hiệu `?` ở `stalk-root` bằng nhãn danh mục `Unknown`, không xóa 2.480 dòng có giá trị này.
- Chia Train/Test theo tỷ lệ 80/20, `stratify=y`, random_state=42.
- Bộ mã hóa được fit chỉ trên tập train. CategoricalNB dùng mã số nguyên không âm; Decision Tree dùng One-Hot Encoding.
- Nhãn `poisonous` được xem là lớp dương khi tính Precision/Recall/F1 trọng tâm.

## 6. Lưu ý
Bộ dữ liệu UCI là dữ liệu mô tả mẫu nấm giả định trong tập dữ liệu lịch sử. Mô hình không phải công cụ nhận diện nấm thật và tuyệt đối không dùng để quyết định ăn nấm.
Nguồn: UCI Machine Learning Repository, Mushroom, https://archive.ics.uci.edu/dataset/73/mushroom
DOI: https://doi.org/10.24432/C5959T
