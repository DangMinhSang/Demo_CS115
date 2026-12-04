"""Small labelled Vietnamese sentence library for the neighbour cards."""

TOPICS: dict[str, list[str]] = {
    "Thể thao": [
        "Đội tuyển bóng đá Việt Nam giành chiến thắng 2-0 trong trận chung kết.",
        "Vận động viên điền kinh đã phá kỷ lục quốc gia ở nội dung chạy 400 mét.",
        "Huấn luyện viên thay đổi đội hình ngay trước giờ bóng lăn.",
        "Cầu thủ ghi bàn thắng quyết định ở phút bù giờ thứ tư.",
        "Giải bóng rổ nhà nghề khởi tranh với sự góp mặt của tám đội.",
    ],
    "Kinh tế": [
        "Ngân hàng Nhà nước quyết định giữ nguyên lãi suất điều hành.",
        "Giá vàng trong nước tăng mạnh theo đà leo thang của thị trường thế giới.",
        "Xuất khẩu gạo của Việt Nam đạt mức cao nhất trong nhiều năm qua.",
        "Doanh nghiệp nhỏ và vừa gặp khó khăn vì chi phí vận tải tăng.",
        "Chỉ số chứng khoán VN-Index đóng cửa phiên giao dịch với mức tăng nhẹ.",
    ],
    "Y tế": [
        "Bệnh viện tỉnh đưa vào sử dụng thêm hai phòng mổ hiện đại.",
        "Bác sĩ khuyến cáo người dân tiêm phòng cúm trước mùa đông.",
        "Bệnh nhân được theo dõi sức khỏe định kỳ tại trạm y tế xã.",
        "Ca phẫu thuật tim hở kéo dài sáu giờ đã thành công tốt đẹp.",
        "Y tá hướng dẫn bệnh nhân cách dùng thuốc đúng liều lượng.",
    ],
    "Thời tiết": [
        "Dự báo đêm nay trời chuyển mưa rào và dông ở khu vực phía Bắc.",
        "Nhiệt độ tại Hà Nội giảm xuống còn 15 độ C vào sáng sớm.",
        "Bão số ba đang di chuyển theo hướng tây tây bắc với sức gió mạnh.",
        "Không khí lạnh tràn về khiến trời rét đậm vào cuối tuần.",
        "Nắng nóng kéo dài khiến mực nước các hồ chứa xuống thấp.",
    ],
    "Công nghệ": [
        "Hãng điện thoại ra mắt mẫu máy mới tích hợp chip xử lý AI.",
        "Lỗ hổng bảo mật trong phần mềm đã được vá khẩn cấp.",
        "Trung tâm dữ liệu của công ty chuyển sang dùng năng lượng mặt trời.",
        "Mô hình ngôn ngữ lớn giúp lập trình viên viết mã nhanh hơn.",
        "Người dùng phản ánh ứng dụng gặp lỗi sau bản cập nhật mới nhất.",
    ],
    "Giáo dục": [
        "Học sinh lớp 12 bước vào kỳ thi tốt nghiệp trung học phổ thông.",
        "Trường đại học công bố điểm chuẩn xét tuyển bằng học bạ.",
        "Giáo viên áp dụng phương pháp dạy học theo dự án cho học sinh.",
        "Bộ Giáo dục điều chỉnh chương trình môn lịch sử ở bậc phổ thông.",
        "Sinh viên năm cuối hoàn thành khóa luận tốt nghiệp trước tháng sáu.",
    ],
    "Pháp luật": [
        "Tòa án nhân dân tuyên phạt bị cáo ba năm tù vì tội lừa đảo.",
        "Luật Đất đai sửa đổi có hiệu lực từ đầu năm sau.",
        "Cơ quan điều tra khởi tố vụ án liên quan đến buôn lậu xăng dầu.",
        "Người dân có quyền khiếu nại quyết định hành chính trái pháp luật.",
        "Hội đồng xét xử nghị án và sẽ tuyên án vào chiều nay.",
    ],
    "Đời sống": [
        "Gia đình tôi sum họp bên mâm cơm tối sau một ngày dài.",
        "Chị hàng xóm trồng thêm mấy chậu hoa trước hiên nhà.",
        "Cuối tuần cả nhà cùng nhau dọn dẹp và sắp xếp lại phòng khách.",
        "Bà kể chuyện ngày xưa cho lũ trẻ nghe mỗi buổi tối.",
        "Mọi người trong xóm quây quần bên ấm trà vào buổi sáng.",
    ],
}
