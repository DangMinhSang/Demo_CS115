# Minh họa PhoBERT + SimCSE tiếng Việt

Ứng dụng Streamlit phục vụ trình bày học thuật về độ tương đồng ngữ nghĩa tiếng Việt. Phiên bản không giám sát dùng `VoVanPhuc/unsup-SimCSE-VietNamese-phobert-base` (như trong `unsup.py`); phiên bản có giám sát sử dụng checkpoint đã tinh chỉnh lại với hard negatives tại `dmsang/sup-simcse-phobert-hardneg` trên Hugging Face Hub (xuất phát từ `VoVanPhuc/sup-SimCSE-VietNamese-phobert-base`), trong khi hai script gốc `sup.py` và `unsup.py` vẫn được giữ nguyên.

## Hai nội dung chính

### 5.1. Minh họa quá trình thực hiện

Người dùng nhập hai câu và xem sáu giai đoạn:

1. Đầu vào đã gửi.
2. Tách từ tiếng Việt bằng PyVi.
3. Token và ID thật từ tokenizer PhoBERT của checkpoint.
4. Embedding câu thật do PhoBERT + SimCSE tạo ra; giao diện minh họa một phần các chiều.
5. Tích vô hướng, chuẩn vector và công thức cosine bằng các giá trị thực.
6. Điểm cosine, thanh vị trí trên thang [-1, 1] và hướng dẫn diễn giải.

Hai phần minh họa bổ sung nằm ngay trong mục 5.1:

- Hình góc cosine ở bước 5 vẽ hai mũi tên từ một gốc chung; góc giữa chúng đúng bằng `arccos(cosine)` tính từ hai embedding 768 chiều thật, không phải hình minh họa. Hình có thang tham chiếu 0°/90°/180° (cùng hướng = cùng nghĩa, vuông góc = không liên quan, ngược hướng = trái nghĩa), kèm ghi chú riêng khi hai mũi tên gần như chồng khít (hai câu gần như đồng nghĩa) hoặc ngược chiều nhau (mô hình xem là trái nghĩa).
- Thẻ lân cận ở bước 6 hiển thị 5 câu gần nhất trong thư viện 40 câu mẫu thuộc 8 chủ đề (`corpus_vi.py`), xếp hạng bằng cosine thật giữa câu nhập và từng câu mẫu. Mỗi thẻ ghi chủ đề, câu và điểm; khi điểm cao nhất vẫn dưới ngưỡng, giao diện nói thẳng là không chủ đề nào thật sự gần thay vì gán một chủ đề.

Giao diện không mô phỏng attention hay tạo dữ liệu trung gian giả. Nếu model không cung cấp token qua giao diện công khai, ứng dụng báo rõ thay vì tự dựng token.

### 5.2. So sánh độ tương đồng giữa các câu

- Bảng chỉnh sửa được nhiều cặp câu và có thể thêm/xóa dòng.
- Bốn cặp ví dụ mặc định với mức độ tương đồng khác nhau.
- Chạy một hoặc cả hai checkpoint theo lô và hiển thị bảng so sánh.
- Có biểu đồ cột, bảng cosine và nhận xét thận trọng dựa trên điểm cùng mức trùng từ bề mặt.

Thanh 0–100 chỉ đổi tuyến tính từ cosine để dễ quan sát: -1 → 0, 0 → 50, 1 → 100. Đây không phải xác suất hay phần trăm chính xác.

## Luồng xử lý thật

    Câu tiếng Việt
      → PyVi tách từ
      → tokenizer PhoBERT
      → checkpoint SentenceTransformer (PhoBERT + SimCSE)
      → embedding câu
      → chuẩn hóa L2
      → cosine similarity

Hai checkpoint:

- Supervised (đã tinh chỉnh hard negatives): `dmsang/sup-simcse-phobert-hardneg` (khởi tạo từ `VoVanPhuc/sup-SimCSE-VietNamese-phobert-base`, huấn luyện bằng `scripts/train_supervised.py` với `Pooling(cls)` + `Dense(tanh)`)
- Unsupervised (giữ nguyên): `VoVanPhuc/unsup-SimCSE-VietNamese-phobert-base`

Model được tải lười khi người dùng chạy lần đầu, dùng CPU và được cache/tái sử dụng giữa các lần gửi. Nội dung nhập được xử lý trên máy chạy ứng dụng, không gửi đến API suy luận.

## Chạy nhanh trên máy hiện tại

Mở PowerShell tại thư mục dự án:

    .\.venv\Scripts\python.exe -m streamlit run app.py

Mở http://127.0.0.1:8501. Dừng server bằng Ctrl+C.

## Cài mới trên Windows

Khuyến nghị Python 3.12:

    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

Lần suy luận đầu cần Internet để tải trọng số từ Hugging Face và cần đủ dung lượng đĩa/RAM. Sau khi cache đầy đủ có thể thử chế độ offline:

    $env:HF_HUB_OFFLINE = "1"
    .\.venv\Scripts\python.exe -m streamlit run app.py

## Giới hạn và cách đọc kết quả

- Mỗi câu tối đa 2.000 ký tự.
- Mỗi lần so sánh tối đa 20 cặp.
- Giới hạn token thật của checkpoint được hiển thị sau khi chạy; câu dài hơn có thể bị tokenizer cắt.
- Cosine nằm trong [-1, 1]; giá trị cao hơn nghĩa là hai vector gần cùng hướng hơn.
- Điểm cao hoặc thấp không tự chứng minh nguyên nhân ngôn ngữ, độ chính xác hay model nào tốt hơn. Đánh giá model cần tập dữ liệu và tiêu chí riêng.

## Kiểm thử

    .\.venv\Scripts\python.exe -m pip install "pytest>=8,<10"
    .\.venv\Scripts\python.exe -m pytest -q

Kiểm thử dùng encoder xác định thay cho tải checkpoint, nhưng vẫn kiểm tra token/ID, embedding, công thức cosine, xử lý nhiều cặp, cache model và trạng thái giao diện.

## Cấu trúc chính

- app.py: khung ứng dụng và hai mục điều hướng chính.
- sections.py: toàn bộ giao diện, biểu đồ và trạng thái của mục 5.1 và 5.2.
- corpus_vi.py: thư viện 40 câu mẫu tiếng Việt có nhãn, chia đều 5 câu cho mỗi chủ đề trong 8 chủ đề.
- visuals.py: tính góc cosine, dựng SVG hai mũi tên và HTML thẻ lân cận (đã escape) cho mục 5.1.
- inference.py: kiểm tra đầu vào, PyVi, tokenizer, tải model, embedding, cosine, xử lý nhiều cặp và tìm kiếm.
- scripts/: xây dựng dữ liệu hard negatives sạch (`build_hard_neg_dataset.py`) và tinh chỉnh model supervised (`train_supervised.py`).
- sup.py, unsup.py: ví dụ gốc của hai checkpoint, không chỉnh sửa.
- tests/: kiểm thử suy luận, huấn luyện hard negatives và giao diện không cần tải model.
- .streamlit/config.toml: theme, localhost và thiết lập telemetry.
- requirements.txt: thư viện cài đặt.
