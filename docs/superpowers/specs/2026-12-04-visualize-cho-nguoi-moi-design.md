# Visualize cho người mới — Tab 5.1 (thiết kế ngắn)

## Mục tiêu

Hai phần trực quan giải thích **cosine là gì** và **kết quả nghĩa là gì**, cho người
chưa biết embedding. Cả hai sống trong tab 5.1, không dùng bản đồ PCA, không thêm
dependency, không đổi hành vi tải model (vẫn lazy khi bấm nút).

## Phần 1 — Hai mũi tên và góc (thêm vào Bước 5)

Hai vector đã chuẩn hóa `a, b` (768 chiều) luôn nằm gọn trong một mặt phẳng 2D, nên vẽ
được **chính xác tuyệt đối**: góc giữa hai mũi tên = `arccos(a·b)`.

```
        ↑  Câu thứ hai
        │ ╱
        │╱  góc 37°
        └────────────→  Câu thứ nhất
```

- Mũi tên A cố định hướng phải; B lệch đúng `θ = arccos(cosine)` độ, ngược chiều kim
  đồng hồ. Không phải hình minh họa — là phép chiếu trực giao bảo toàn góc.
- Cung màu giữa hai mũi tên + nhãn "góc 37°" và "cos = 0.8000".
- Thanh tham chiếu ba mốc: **0° cùng nghĩa · 90° không liên quan · 180° trái nghĩa**,
  kèm con trỏ ở vị trí góc đo được.
- Vẽ bằng SVG nội tuyến (`st.markdown(..., unsafe_allow_html=True)`) — không cần
  matplotlib/plotly, nét sắc, có `aria-label`.
- `cos = 1` hoặc `cos = -1` (song song/ngược hướng) xử lý riêng: hai mũi tên trùng
  hoặc đối nhau, không chia cho 0.

Hàm thuần: `angle_degrees(a, b) -> float` và `angle_svg(angle, score) -> str`, test offline.

## Phần 2 — Thẻ "câu gần nhất" (thêm vào Bước 6)

Thư viện 40 câu mẫu tiếng Việt, 8 chủ đề × 5 câu (Thể thao, Kinh tế, Y tế, Thời tiết,
Công nghệ, Giáo dục, Pháp luật, Đời sống) trong `corpus_vi.py`. Với mỗi câu người dùng,
hiện 5 câu gần nhất:

```
Câu thứ nhất: "Đội tuyển Việt Nam thắng Thái Lan 2-0"
  ● Thể thao    "CLB Hà Nội vượt qua Bình Dương"    ████████ 0.82
  ● Thể thao    "Tuyển Nhật Bản đánh bại Hàn Quốc"  ███████  0.79
  ○ Kinh tế     "Giá vé trận đấu tăng 20%"          ██       0.31
```

- Điểm là cosine thật 768 chiều với từng câu mẫu; thanh tỉ lệ theo điểm.
- Encode 40 câu mẫu một lần cho mỗi model, lưu trong `st.session_state` theo `model_key`
  (≈0,3 giây CPU). Không gọi lại khi người dùng đổi câu.
- Nhãn chủ đề tô màu theo bảng màu cố định, có chú thích.

## Ranh giới

- Chỉ tab 5.1. Không đổi 5.2, không thay `compare_sentences`, không thêm dependency.
- Không nói đây là attention hay nội suy; caption nói rõ: góc và lân cận chỉ dựa trên
  embedding của câu, không phải model "suy nghĩ" ra thế.
- Không lưu vector vào đĩa.

## Thành phần

| File | Thay đổi |
|---|---|
| `corpus_vi.py` (mới) | `TOPICS: dict[str, list[str]]` — 8 chủ đề × 5 câu |
| `inference.py` | `angle_degrees`, `Neighbor`, `find_neighbors(model_key, vector, top_k)` |
| `visuals.py` (mới) | `angle_svg(...)`, `topic_color(...)` — thuần chuỗi, test offline |
| `sections.py` | chèn góc vào Bước 5, chèn thẻ lân cận vào Bước 6, cache corpus theo session |
| `tests/test_visuals.py` (mới) | góc đúng 0/60/90/180°, clip, SVG có aria-label, thẻ xếp đúng thứ tự |
| `tests/test_app.py` | mở rộng: sau khi chạy, có SVG góc và 5 thẻ lân cận mỗi câu |
| `README.md` | mô tả hai phần mới |

## Rủi ro

- Corpus 40 câu do tôi viết tay: ngắn, khô, có thể lặp từ. Nếu người xem thấy nhạt,
  thay bằng câu lấy từ dữ liệu thật (ViANLI/XNLI đã có trong pipeline) sau.
- Một số câu người dùng có thể không gần chủ đề nào (điểm top ~0.25). UI hiện đúng số,
  kèm câu ghi chú "không gần chủ đề nào trong thư viện" khi top < 0.35.
