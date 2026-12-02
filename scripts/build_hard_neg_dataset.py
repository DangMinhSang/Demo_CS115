"""Build a leak-free Vietnamese Supervised SimCSE triplet dataset (sent0, sent1, sent2)."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from collections import defaultdict
from pathlib import Path

from datasets import load_dataset

from scripts.validate_supervised_data import validate_file


DEFAULT_OUT_CSV = Path(__file__).resolve().parents[1] / "data" / "train_vi_hardneg.csv"


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip()).casefold()


def _cap_first(text: str) -> str:
    return text[:1].upper() + text[1:] if text else text


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))


def lexical_overlap(left: str, right: str) -> float:
    """Jaccard overlap of surface word sets; used to audit the triplet distribution."""
    left_words, right_words = _tokens(left), _tokens(right)
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


def lexical_gap(anchor: str, positive: str, hard_negative: str) -> float:
    """Surface overlap advantage of the hard negative over the positive."""
    return lexical_overlap(anchor, hard_negative) - lexical_overlap(anchor, positive)


def _clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    return text


def _load_forbidden_sentences(eval_json: Path | None) -> set[str]:
    forbidden: set[str] = set()
    if eval_json and eval_json.exists():
        payload = json.loads(eval_json.read_text(encoding="utf-8"))
        for item in payload.get("triplets", []):
            forbidden.add(_norm(item["anchor"]))
            forbidden.add(_norm(item["positive"]))
            forbidden.add(_norm(item["hard_negative"]))
        for left, right in payload.get("unrelated_pairs", []):
            forbidden.add(_norm(left))
            forbidden.add(_norm(right))

    for split in ("validation", "test"):
        try:
            ds = load_dataset("uitnlp/ViANLI", split=split)
            for row in ds:
                forbidden.add(_norm(row["premise"]))
                forbidden.add(_norm(row["hypothesis"]))
        except Exception:
            pass
        try:
            ds_x = load_dataset("facebook/xnli", "vi", split=split)
            for row in ds_x:
                forbidden.add(_norm(row["premise"]))
                forbidden.add(_norm(row["hypothesis"]))
        except Exception:
            pass
    return forbidden


def collect_vianli_triplets() -> list[tuple[str, str, str]]:
    ds = load_dataset("uitnlp/ViANLI", split="train")
    by_premise = defaultdict(lambda: defaultdict(list))
    for row in ds:
        if row["label"] in ("entailment", "contradiction"):
            by_premise[row["premise"].strip()][row["label"]].append(row["hypothesis"].strip())

    triplets: list[tuple[str, str, str]] = []
    for premise, labels in by_premise.items():
        ents = labels["entailment"]
        cons = labels["contradiction"]
        if not ents or not cons:
            continue
        for i in range(max(len(ents), len(cons))):
            pos = ents[i % len(ents)]
            neg = cons[i % len(cons)]
            triplets.append((premise, pos, neg))
    return triplets


def collect_xnli_triplets(limit: int = 6000) -> list[tuple[str, str, str]]:
    if limit <= 0:
        return []
    ds = load_dataset("facebook/xnli", "vi", split="train", streaming=True)
    by_premise = defaultdict(dict)
    triplets: list[tuple[str, str, str]] = []
    seen_premises: set[str] = set()

    for row in ds:
        label = row["label"]
        if label not in (0, 2):
            continue
        prem = _clean_text(row["premise"])
        hyp = _clean_text(row["hypothesis"])
        if not (20 <= len(prem) <= 220 and 15 <= len(hyp) <= 180):
            continue
        by_premise[prem][label] = hyp
        if 0 in by_premise[prem] and 2 in by_premise[prem] and prem not in seen_premises:
            seen_premises.add(prem)
            triplets.append((prem, by_premise[prem][0], by_premise[prem][2]))
            if len(triplets) >= limit:
                break
    return triplets


def generate_role_reversal_triplets(rng: random.Random, target_count: int = 3500) -> list[tuple[str, str, str]]:
    """Generate active/passive and subject-object swap triplets disjoint from eval entities."""
    sports_teams = [
        "CLB Hà Nội", "CLB Bình Dương", "tuyển Nhật Bản", "tuyển Hàn Quốc",
        "tuyển Indonesia", "tuyển Malaysia", "tuyển Pháp", "tuyển Đức",
        "đội bóng chuyền nữ", "đội tuyển bóng rổ", "đội chủ nhà", "đội á quân",
    ]
    sports_verbs = [
        ("đánh bại", "bị", "vượt qua", "thua"),
        ("thắng đậm", "bị", "khuất phục", "thua đậm"),
        ("vượt qua", "bị", "loại khỏi giải bởi", "thất bại trước"),
        ("loại trực tiếp", "bị", "loại bởi", "gục ngã trước"),
    ]

    org_actors = [
        "tập đoàn viễn thông", "hãng công nghệ", "doanh nghiệp xuất khẩu",
        "nhà máy dệt may", "trung tâm ngoại ngữ", "đối tác chiến lược",
        "ban tổ chức", "hội đồng chuyên môn", "cơ quan kiểm toán",
        "nhóm thiết kế", "phòng kỹ thuật", "ban biên tập",
        "tòa soạn báo", "trường đại học", "viện nghiên cứu",
    ]
    # Every syn_passive phrase must express the same role direction as "{b} {prep} {a} {verb}."
    org_verbs = [
        ("tuyên dương", "được", "được biểu dương bởi"),
        ("khen thưởng", "được", "được trao thưởng bởi"),
        ("hỗ trợ", "được", "được giúp đỡ bởi"),
        ("tài trợ cho", "được", "nhận hỗ trợ từ"),
        ("đào tạo", "được", "được huấn luyện bởi"),
        ("phỏng vấn", "được", "được trao đổi bởi"),
        ("phê bình", "bị", "bị khiển trách bởi"),
        ("cảnh cáo", "bị", "bị nhắc nhở nghiêm khắc bởi"),
        ("kiểm tra", "bị", "bị rà soát bởi"),
        ("thay thế", "bị", "bị thế chỗ bởi"),
        ("sáp nhập", "bị", "bị hợp nhất vào"),
        ("kiện", "bị", "bị đưa ra tòa bởi"),
    ]

    people = [
        "anh Hùng", "chị Mai", "bác Tuấn", "cô Hà", "kỹ sư Nam",
        "chuyên gia Linh", "nhà báo Dũng", "kiến trúc sư Quang",
        "quản lý Thảo", "thực tập sinh Khoa", "tác giả Vy", "nhà đầu tư Long",
    ]
    transfer_templates = [
        (
            "{a} gửi bản kế hoạch cho {b}.",
            "{b} nhận được bản kế hoạch do {a} gửi.",
            "{b} gửi bản kế hoạch cho {a}.",
        ),
        (
            "{a} chuyển khoản tiền thanh toán cho {b}.",
            "{b} đã nhận khoản tiền thanh toán từ {a}.",
            "{b} chuyển khoản tiền thanh toán cho {a}.",
        ),
        (
            "{a} cho {b} mượn máy ảnh để tác nghiệp.",
            "{b} mượn máy ảnh của {a} để tác nghiệp.",
            "{b} cho {a} mượn máy ảnh để tác nghiệp.",
        ),
        (
            "{a} bàn giao toàn bộ mã nguồn cho {b}.",
            "{b} tiếp nhận toàn bộ mã nguồn từ {a}.",
            "{b} bàn giao toàn bộ mã nguồn cho {a}.",
        ),
        (
            "{a} bán lại lô hàng thiết bị cho {b}.",
            "{b} mua lại lô hàng thiết bị từ {a}.",
            "{b} bán lại lô hàng thiết bị cho {a}.",
        ),
        (
            "{a} nhường quyền phát biểu cho {b}.",
            "{b} được {a} nhường quyền phát biểu.",
            "{b} nhường quyền phát biểu cho {a}.",
        ),
        (
            "{a} hướng dẫn {b} sử dụng phần mềm mới.",
            "{b} được {a} chỉ dẫn cách dùng phần mềm mới.",
            "{b} hướng dẫn {a} sử dụng phần mềm mới.",
        ),
        (
            "{a} bảo vệ quan điểm của {b} trong cuộc họp.",
            "Quan điểm của {b} được {a} lên tiếng bảo vệ trong cuộc họp.",
            "{b} bảo vệ quan điểm của {a} trong cuộc họp.",
        ),
    ]

    triplets: list[tuple[str, str, str]] = []

    for a in sports_teams:
        for b in sports_teams:
            if a == b:
                continue
            for v_act, prep, _v_syn, v_rev in sports_verbs:
                s0 = _cap_first(f"{a} {v_act} {b}.")
                s1 = _cap_first(f"{b} {prep} {a} {v_act}.")
                s2_a = _cap_first(f"{a} {prep} {b} {v_act}.")
                s2_b = _cap_first(f"{b} {v_act} {a}.")
                triplets.append((s0, s1, s2_a))
                triplets.append((s0, _cap_first(f"{b} {v_rev} {a}."), s2_b))
                triplets.append((s1, s0, s2_a))

    for _ in range(target_count):
        a, b = rng.sample(org_actors, 2)
        verb, prep, syn_passive = rng.choice(org_verbs)
        base_v = verb[:-4] if verb.endswith(" cho") else verb
        s0 = _cap_first(f"{a} {verb} {b}.")
        s1 = _cap_first(f"{b} {prep} {a} {base_v}.")
        s2_pas = _cap_first(f"{a} {prep} {b} {base_v}.")
        s2_act = _cap_first(f"{b} {verb} {a}.")
        triplets.append((s0, s1, s2_pas))
        triplets.append((s0, s1, s2_act))
        triplets.append((s1, _cap_first(f"{b} {syn_passive} {a}."), s2_act))

    actor_pairs = [
        ("cậu bé", "chú chó nhỏ"),
        ("kỹ sư phần mềm", "nhóm thiết kế"),
        ("công ty mẹ", "chi nhánh khu vực"),
        ("huấn luyện viên", "các vận động viên trẻ"),
        ("ban kiểm soát", "phòng kế toán"),
        ("nhà cung cấp", "siêu thị địa phương"),
        ("bảo vệ tòa nhà", "nhân viên giao hàng"),
        ("chuyên gia an ninh mạng", "nhóm tin tặc"),
        ("xe cứu hỏa", "chiếc xe tải"),
        ("con hổ", "con nai"),
        ("con cáo", "đàn gà"),
        ("giáo sư", "sinh viên cao học"),
        ("kiểm toán viên", "doanh nghiệp tư nhân"),
        ("chủ đầu tư", "nhà thầu xây dựng"),
        ("biên tập viên", "tác giả trẻ"),
        ("đội tuyển bóng chuyền", "đối thủ cùng bảng"),
        ("nhà tài trợ", "ban tổ chức sự kiện"),
        ("người mua", "người bán"),
        ("bác sĩ nội trú", "y tá trực ca"),
        ("công tố viên", "luật sư bào chữa"),
    ]
    transitive_actions = [
        ("theo dõi sát sao", "được", "được quan sát kỹ bởi"),
        ("hỗ trợ khẩn cấp", "được", "được tiếp ứng kịp thời bởi"),
        ("kiểm tra định kỳ", "bị", "bị rà soát định kỳ bởi"),
        ("đánh giá chất lượng", "được", "được thẩm định chất lượng bởi"),
        ("phê bình gay gắt", "bị", "bị chỉ trích nặng nề bởi"),
        ("vượt lên dẫn trước", "bị", "bị bỏ lại phía sau bởi"),
        ("bảo vệ an toàn cho", "được", "được che chở bởi"),
        ("thay thế hoàn toàn", "bị", "bị thế chỗ hoàn toàn bởi"),
        ("ngăn chặn kịp thời", "bị", "bị chặn đứng kịp thời bởi"),
        ("khen ngợi hết lời", "được", "nhận lời tán dương từ"),
    ]
    for _ in range(target_count // 2):
        a, b = rng.choice(actor_pairs)
        if rng.random() < 0.5:
            a, b = b, a
        verb, prep, syn_passive = rng.choice(transitive_actions)
        base_v = verb[:-4] if verb.endswith(" cho") else verb
        s0 = _cap_first(f"{a} {verb} {b}.")
        s1 = _cap_first(f"{b} {prep} {a} {base_v}.")
        s1_syn = _cap_first(f"{b} {syn_passive} {a}.")
        s2_act = _cap_first(f"{b} {verb} {a}.")
        s2_pas = _cap_first(f"{a} {prep} {b} {base_v}.")
        triplets.append((s0, s1, s2_act))
        triplets.append((s0, s1_syn, s2_pas))
        triplets.append((s1, s0, s2_act))

    possessive_actors = [
        ("cơ quan thuế", "công ty logistics"),
        ("phòng pháp chế", "đối tác nước ngoài"),
        ("kỹ sư vận hành", "đội bảo trì"),
        ("học viên cao học", "nhóm nghiên cứu"),
        ("hãng phần mềm", "khách hàng doanh nghiệp"),
        ("trung tâm kiểm định", "xưởng sản xuất"),
        ("hậu vệ cánh", "tiền đạo đội bạn"),
        ("đội tuyển bơi lội", "đoàn thể thao chủ nhà"),
    ]
    possessive_templates = [
        ("{a} kiểm tra sổ sách kế toán của {b}.", "Sổ sách kế toán của {b} được {a} tiến hành kiểm tra.", "{b} kiểm tra sổ sách kế toán của {a}."),
        ("{a} sửa chữa lỗi kỹ thuật trong sản phẩm của {b}.", "Lỗi kỹ thuật trong sản phẩm của {b} được {a} khắc phục.", "{b} sửa chữa lỗi kỹ thuật trong sản phẩm của {a}."),
        ("{a} cản phá đường chuyền bóng của {b}.", "Đường chuyền bóng của {b} bị {a} chặn đứng.", "{b} cản phá đường chuyền bóng của {a}."),
        ("{a} phê duyệt kế hoạch ngân sách của {b}.", "Kế hoạch ngân sách của {b} được {a} thông qua.", "{b} phê duyệt kế hoạch ngân sách của {a}."),
        ("{a} phản bác lập luận trong bài viết của {b}.", "Lập luận trong bài viết của {b} bị {a} bác bỏ.", "{b} phản bác lập luận trong bài viết của {a}."),
        ("{a} tài trợ trang thiết bị cho phòng học của {b}.", "Phòng học của {b} được {a} cấp trang thiết bị.", "{b} tài trợ trang thiết bị cho phòng học của {a}."),
    ]
    for a, b in possessive_actors:
        for t_act, t_pos, t_neg in possessive_templates:
            for x, y in ((a, b), (b, a)):
                s0 = _cap_first(t_act.format(a=x, b=y))
                s1 = _cap_first(t_pos.format(a=x, b=y))
                s2 = _cap_first(t_neg.format(a=x, b=y))
                triplets.append((s0, s1, s2))
                triplets.append((s1, s0, s2))

    for _ in range(target_count):
        a, b = rng.sample(people, 2)
        t_act, t_pos, t_neg = rng.choice(transfer_templates)
        s0 = _cap_first(t_act.format(a=a, b=b))
        s1 = _cap_first(t_pos.format(a=a, b=b))
        s2 = _cap_first(t_neg.format(a=a, b=b))
        triplets.append((s0, s1, s2))
        triplets.append((s1, s0, s2))

    rng.shuffle(triplets)
    return triplets[:target_count]


def generate_negation_triplets(rng: random.Random, target_count: int = 1500) -> list[tuple[str, str, str]]:
    """Generate minimal-edit negation vs paraphrase triplets across diverse domains."""
    base_items = [
        ("Ứng dụng thanh toán hỗ trợ quét mã QR.", "Phần mềm chi trả cho phép người dùng thanh toán bằng mã QR.", "Ứng dụng thanh toán không hỗ trợ quét mã QR."),
        ("Đội ngũ kỹ thuật đã khắc phục sự cố máy chủ.", "Các kỹ sư vừa xử lý xong lỗi của hệ thống máy chủ.", "Đội ngũ kỹ thuật chưa khắc phục sự cố máy chủ."),
        ("Khóa học trực tuyến cấp chứng chỉ sau khi hoàn tất.", "Học viên được nhận giấy chứng nhận khi học xong chương trình.", "Khóa học trực tuyến không cấp chứng chỉ sau khi hoàn tất."),
        ("Nhà hàng phục vụ đồ ăn chay vào ngày rằm.", "Quán ăn có thực đơn món chay trong các ngày rằm.", "Nhà hàng không phục vụ đồ ăn chay vào ngày rằm."),
        ("Dự án điện mặt trời đã đi vào vận hành.", "Công trình năng lượng mặt trời chính thức hoạt động rồi.", "Dự án điện mặt trời chưa đi vào vận hành."),
        ("Thí nghiệm hóa học này an toàn cho học sinh.", "Bài thực hành hóa học hoàn toàn vô hại với người học.", "Thí nghiệm hóa học này không an toàn cho học sinh."),
        ("Hợp đồng lao động quy định rõ thời gian thử việc.", "Văn bản thỏa thuận việc làm nêu cụ thể số ngày thử việc.", "Hợp đồng lao động không quy định thời gian thử việc."),
        ("Xe buýt tuyến số 8 dừng trước cổng bệnh viện.", "Tuyến xe buýt số 8 có điểm đón trả khách ngay cổng viện.", "Xe buýt tuyến số 8 không dừng trước cổng bệnh viện."),
        ("Bệnh nhân có thể uống thuốc trước bữa sáng.", "Người bệnh được phép dùng thuốc lúc bụng đói buổi sáng.", "Bệnh nhân không được uống thuốc trước bữa sáng."),
        ("Thiết bị cảm biến hoạt động bình thường dưới trời mưa.", "Cảm biến vẫn chạy ổn định khi thời tiết có mưa.", "Thiết bị cảm biến không hoạt động dưới trời mưa."),
        ("Thành phố giữ nguyên mức giá vé bảo tàng năm nay.", "Tiền vé vào cổng bảo tàng trong năm nay không thay đổi.", "Thành phố không giữ nguyên mức giá vé bảo tàng năm nay."),
        ("Người tham dự cần mang theo giấy tờ tùy thân.", "Khách mời phải xuất trình căn cước khi làm thủ tục vào cửa.", "Người tham dự không cần mang theo giấy tờ tùy thân."),
        ("Phòng khám tiếp nhận bệnh nhân vào buổi tối.", "Cơ sở y tế vẫn khám chữa bệnh trong khung giờ tối.", "Phòng khám không còn tiếp nhận bệnh nhân vào buổi tối."),
        ("Cầu thủ chủ lực kịp bình phục trước trận chung kết.", "Ngôi sao của đội đã khỏi chấn thương để sẵn sàng thi đấu.", "Cầu thủ chủ lực chưa kịp bình phục trước trận chung kết."),
        ("Phần mềm mới tương thích với máy tính cấu hình yếu.", "Ứng dụng vừa ra mắt chạy tốt trên các thiết bị đời cũ.", "Phần mềm mới không tương thích với máy tính cấu hình yếu."),
        ("Tòa án chấp nhận đơn kháng cáo của bị đơn.", "Hội đồng xét xử đồng ý xem xét lại vụ án theo đơn kháng cáo.", "Tòa án bác bỏ đơn kháng cáo của bị đơn."),
        ("Chuyến tàu đêm chạy xuyên suốt dịp lễ.", "Tàu hỏa ban đêm vẫn hoạt động liên tục trong kỳ nghỉ.", "Chuyến tàu đêm ngừng chạy trong dịp lễ."),
        ("Giáo viên cho phép sinh viên sử dụng tài liệu mở.", "Người học được tham khảo giáo trình khi làm bài.", "Giáo viên cấm sinh viên sử dụng tài liệu mở."),
        ("Vườn quốc gia mở cửa đón khách tham quan mùa thu.", "Khu bảo tồn thiên nhiên cho phép du khách vào tham quan dịp thu.", "Vườn quốc gia đóng cửa không đón khách tham quan mùa thu."),
        ("Báo cáo môi trường đạt tiêu chuẩn kiểm định độc lập.", "Tài liệu đánh giá tác động môi trường đáp ứng mọi yêu cầu.", "Báo cáo môi trường không đạt tiêu chuẩn kiểm định độc lập."),
    ]

    subjects = [
        "Công ty bảo hiểm", "Cửa hàng trực tuyến", "Nền tảng học trực tuyến",
        "Trung tâm dữ liệu", "Hãng hàng không", "Kho lưu trữ số",
        "Đơn vị vận chuyển", "Cơ quan thuế", "Ban quản lý chung cư",
        "Trạm y tế phường", "Nhà xuất bản", "Phòng thí nghiệm vật liệu",
        "Ứng dụng giao đồ ăn", "Hệ thống kế toán", "Trung tâm bảo hành",
        "Cổng dịch vụ công", "Đài truyền hình", "Hiệp hội doanh nghiệp",
    ]
    predicates = [
        ("lưu giữ lịch sử giao dịch của người dùng", "ghi lại toàn bộ các lượt giao dịch trước đây", "không lưu giữ lịch sử giao dịch của người dùng", "chưa lưu giữ lịch sử giao dịch của người dùng"),
        ("cho phép đổi trả sản phẩm trong bảy ngày", "hỗ trợ khách hàng hoàn hàng trong vòng một tuần", "không cho phép đổi trả sản phẩm trong bảy ngày", "từ chối cho đổi trả sản phẩm trong bảy ngày"),
        ("yêu cầu xác thực hai lớp khi đăng nhập", "bắt buộc người dùng nhập mã bảo mật bổ sung lúc vào tài khoản", "không yêu cầu xác thực hai lớp khi đăng nhập", "bỏ qua bước xác thực hai lớp khi đăng nhập"),
        ("cung cấp bản sao miễn phí cho sinh viên", "tặng tài liệu không tính phí cho người học", "không cung cấp bản sao miễn phí cho sinh viên", "chẳng cung cấp bản sao miễn phí cho sinh viên"),
        ("duy trì hoạt động bảo trì định kỳ mỗi tháng", "tiến hành kiểm tra kỹ thuật đều đặn hằng tháng", "không duy trì hoạt động bảo trì định kỳ mỗi tháng", "ngừng hoạt động bảo trì định kỳ mỗi tháng"),
        ("công bố kết quả đánh giá chất lượng công khai", "đăng tải minh bạch số liệu kiểm định cho mọi người xem", "không công bố kết quả đánh giá chất lượng công khai", "chưa công bố kết quả đánh giá chất lượng công khai"),
        ("chấp thuận thanh toán bằng ví điện tử nội địa", "nhận chi trả qua các ứng dụng ví điện tử trong nước", "không chấp thuận thanh toán bằng ví điện tử nội địa", "từ chối thanh toán bằng ví điện tử nội địa"),
        ("áp dụng chính sách giảm phí cho người cao tuổi", "ưu đãi giảm giá dịch vụ đối với khách hàng lớn tuổi", "không áp dụng chính sách giảm phí cho người cao tuổi", "không còn áp dụng chính sách giảm phí cho người cao tuổi"),
        ("gửi thông báo nhắc lịch qua tin nhắn", "nhắn tin cảnh báo thời hạn cho khách hàng", "không gửi thông báo nhắc lịch qua tin nhắn", "chưa từng gửi thông báo nhắc lịch qua tin nhắn"),
        ("hỗ trợ xuất hóa đơn điện tử ngay lập tức", "cấp chứng từ điện tử tự động sau khi thanh toán", "không hỗ trợ xuất hóa đơn điện tử ngay lập tức", "ngưng hỗ trợ xuất hóa đơn điện tử"),
        ("mở rộng phạm vi phục vụ sang các tỉnh lân cận", "triển khai thêm dịch vụ ở nhiều địa phương xung quanh", "không mở rộng phạm vi phục vụ sang các tỉnh lân cận", "chưa mở rộng phạm vi phục vụ sang các tỉnh lân cận"),
        ("cho phép hủy lịch hẹn trước hai tiếng", "hỗ trợ người dùng dời hoặc bỏ cuộc hẹn trước 2 giờ", "không cho phép hủy lịch hẹn trước hai tiếng", "cấm hủy lịch hẹn trước hai tiếng"),
        ("tích hợp tính năng sao lưu tự động lên đám mây", "tự động đồng bộ dữ liệu dự phòng trên máy chủ từ xa", "không tích hợp tính năng sao lưu tự động lên đám mây", "thiếu tính năng sao lưu tự động lên đám mây"),
        ("cam kết hoàn tiền nếu giao hàng trễ hẹn", "bồi hoàn chi phí khi đơn hàng đến muộn hơn dự kiến", "không cam kết hoàn tiền nếu giao hàng trễ hẹn", "từ chối hoàn tiền nếu giao hàng trễ hẹn"),
    ]

    triplets = list(base_items)
    for subj in subjects:
        for pos1, pos2, neg1, neg2 in predicates:
            triplets.append((f"{subj} {pos1}.", f"{subj} {pos2}.", f"{subj} {neg1}."))
            triplets.append((f"{subj} {pos2}.", f"{subj} {pos1}.", f"{subj} {neg2}."))

    short_negs = [
        ("Trời hôm nay có nắng.", "Thời tiết hôm nay nắng ráo.", "Trời hôm nay không có nắng."),
        ("Cà phê ở quán này rất ngon.", "Đồ uống tại tiệm cà phê này cực kỳ đậm vị.", "Cà phê ở quán này không ngon."),
        ("Chị ấy biết lái ô tô.", "Cô ấy đã thành thạo việc điều khiển xe hơi.", "Chị ấy chưa biết lái ô tô."),
        ("Cửa sổ đang mở toang.", "Cánh cửa sổ hiện được mở rộng.", "Cửa sổ không hề mở."),
        ("Tối nay cả nhà ăn cơm ở nhà.", "Gia đình sẽ dùng bữa tối tại nhà hôm nay.", "Tối nay cả nhà không ăn cơm ở nhà."),
        ("Bức thư đã được gửi đi sáng nay.", "Người ta vừa chuyển lá thư đi vào buổi sáng.", "Bức thư chưa được gửi đi."),
        ("Chiếc đồng hồ chạy rất chính xác.", "Đồng hồ báo đúng giờ từng giây.", "Chiếc đồng hồ chạy không chính xác."),
        ("Họ đồng ý ký vào biên bản.", "Hai bên chấp thuận xác nhận nội dung văn bản.", "Họ từ chối ký vào biên bản."),
        ("Con đường này cho xe tải đi qua.", "Xe chở hàng được phép lưu thông trên tuyến đường này.", "Con đường này cấm xe tải đi qua."),
        ("Phim chiếu rạp tuần này rất hấp dẫn.", "Bộ phim mới ngoài rạp có nội dung cuốn hút.", "Phim chiếu rạp tuần này chẳng hấp dẫn chút nào."),
        ("Ngày mai anh ấy đi làm sớm.", "Sáng mai bạn ấy đến công sở từ sớm.", "Ngày mai anh ấy không đi làm."),
        ("Cậu ta thích uống trà sữa.", "Bạn nam đó rất chuộng trà sữa.", "Cậu ta ghét uống trà sữa."),
        ("Đội bóng đã ghi được bàn thắng.", "Các cầu thủ vừa sút tung lưới đối thủ.", "Đội bóng chưa ghi được bàn thắng nào."),
        ("Máy điều hòa đang bật lạnh.", "Thiết bị làm mát trong phòng đang hoạt động.", "Máy điều hòa đang tắt hoàn toàn."),
    ]
    daily_actors = ["Bạn Nam", "Chị Hương", "Anh Khoa", "Cô Hạnh", "Em bé", "Nhóm bạn", "Khách hàng", "Người lái xe"]
    daily_actions = [
        ("thích nghe nhạc cổ điển", "rất ưa chuộng dòng nhạc cổ điển", "ghét nghe nhạc cổ điển", "không thích nghe nhạc cổ điển"),
        ("uống nước cam mỗi sáng", "dùng một ly nước cam vào đầu ngày", "không uống nước cam vào buổi sáng", "chưa từng uống nước cam buổi sáng"),
        ("đọc sách trước khi ngủ", "xem vài trang sách vào buổi tối", "không đọc sách trước khi ngủ", "ngừng đọc sách vào buổi tối"),
        ("mang theo áo mưa khi ra ngoài", "chuẩn bị sẵn áo mưa lúc đi đường", "không mang theo áo mưa khi ra ngoài", "quên chẳng mang áo mưa khi ra ngoài"),
        ("hoàn thành bài tập đúng hạn", "làm xong bài được giao trước giờ chốt", "chưa hoàn thành bài tập đúng hạn", "không hoàn thành bài tập đúng hạn"),
        ("tham gia buổi tập thể dục sáng nay", "có mặt ở lớp vận động đầu ngày", "không tham gia buổi tập thể dục sáng nay", "vắng mặt ở buổi tập thể dục sáng nay"),
    ]
    for actor in daily_actors:
        for p1, p2, n1, n2 in daily_actions:
            triplets.append((f"{actor} {p1}.", f"{actor} {p2}.", f"{actor} {n1}."))
            triplets.append((f"{actor} {p2}.", f"{actor} {p1}.", f"{actor} {n2}."))
    triplets.extend(short_negs)
    rng.shuffle(triplets)
    return triplets[:target_count]


def generate_antonym_triplets(rng: random.Random, target_count: int = 1200) -> list[tuple[str, str, str]]:
    """Generate minimal-edit antonym & numeric/condition contrast triplets."""
    subjects_metrics = [
        ("Doanh thu bán lẻ trực tuyến", "Lượng tiền thu về từ thương mại điện tử"),
        ("Tỷ lệ người dân sử dụng phương tiện công cộng", "Phần trăm hành khách đi xe buýt và tàu điện"),
        ("Sản lượng lúa gạo xuất khẩu", "Khối lượng gạo bán ra thị trường nước ngoài"),
        ("Chỉ số chất lượng không khí buổi sáng", "Mức độ trong lành của bầu không khí đầu ngày"),
        ("Chi phí vận hành hệ thống máy chủ", "Số tiền chi trả để duy trì hạ tầng server"),
        ("Số lượng hồ sơ đăng ký trực tuyến", "Tổng số đơn nộp qua mạng Internet"),
        ("Thời gian chờ xử lý thủ tục hành chính", "Khoảng thời gian người dân phải đợi giải quyết giấy tờ"),
        ("Mức độ hài lòng của khách hàng", "Điểm đánh giá tích cực từ người tiêu dùng"),
        ("Nhiệt độ trung bình tại vùng núi phía Bắc", "Nền nhiệt đo được ở các tỉnh miền núi Bắc Bộ"),
        ("Giá trị cổ phiếu của nhóm ngành năng lượng", "Thị giá chứng khoán thuộc lĩnh vực điện lực"),
        ("Lượng khách quốc tế đến tham quan di sản", "Số du khách nước ngoài ghé thăm khu di tích"),
        ("Tốc độ tăng trưởng của ngành công nghiệp phần mềm", "Nhịp độ phát triển thuộc lĩnh vực sản xuất phần mềm"),
        ("Ngân sách đầu tư cho hạ tầng giao thông đô thị", "Khoản kinh phí dành cho đường sá trong thành phố"),
        ("Nhu cầu tuyển dụng kỹ sư tự động hóa", "Số lượng vị trí cần tìm nhân sự điều khiển tự động"),
    ]
    antonym_pairs = [
        ("tăng mạnh trong quý ba", "leo thang đáng kể vào quý ba", "giảm mạnh trong quý ba"),
        ("đạt mức cao kỷ lục", "chạm ngưỡng lớn chưa từng có", "xuống mức thấp kỷ lục"),
        ("cải thiện rõ rệt so với năm ngoái", "chuyển biến tích cực hơn năm trước", "suy giảm rõ rệt so với năm ngoái"),
        ("ổn định suốt nhiều tháng liền", "duy trì trạng thái vững vàng nhiều tháng", "biến động dữ dội suốt nhiều tháng liền"),
        ("vượt xa dự báo ban đầu", "cao hơn nhiều so với ước tính trước đó", "thấp hơn nhiều so với dự báo ban đầu"),
        ("diễn biến thuận lợi ngoài mong đợi", "tiến triển suôn sẻ vượt kỳ vọng", "gặp trở ngại nặng nề ngoài mong đợi"),
    ]

    qual_subjects = [
        ("Phương pháp nén dữ liệu mới", "Kỹ thuật mã hóa dung lượng tệp tin vừa công bố"),
        ("Giao diện của ứng dụng ngân hàng", "Thiết kế màn hình phần mềm giao dịch tài chính"),
        ("Quy trình xét duyệt hồ sơ vay", "Các bước thẩm định giấy tờ đề nghị cấp vốn"),
        ("Mạng lưới giao thông khu vực ngoại thành", "Hệ thống đường sá ở các huyện ven đô"),
        ("Chính sách bảo mật thông tin cá nhân", "Quy định bảo vệ dữ liệu riêng tư của người dùng"),
        ("Hiệu suất làm việc của dây chuyền tự động", "Năng suất vận hành của hệ thống robot sản xuất"),
        ("Bộ công cụ phân tích văn bản tiếng Việt", "Phần mềm xử lý ngôn ngữ Việt vừa phát hành"),
        ("Kế hoạch phân phối hàng hóa dịp cuối năm", "Phương án điều phối sản phẩm vào tháng chạp"),
        ("Chương trình đào tạo kỹ năng thực hành", "Khóa huấn luyện nghiệp vụ chuyên môn"),
        ("Giải pháp tiết kiệm điện cho tòa nhà văn phòng", "Biện pháp giảm tiêu thụ điện năng tại công sở"),
    ]
    qual_antonyms = [
        ("rất đơn giản và dễ sử dụng", "cực kỳ trực quan, thuận tiện thao tác", "rất phức tạp và khó sử dụng"),
        ("vận hành êm ái và nhanh chóng", "chạy mượt mà với tốc độ cao", "vận hành ì ạch và chậm chạp"),
        ("hoàn toàn miễn phí cho thành viên", "không thu bất kỳ khoản tiền nào từ hội viên", "tính phí rất cao đối với thành viên"),
        ("được triển khai rộng rãi toàn quốc", "áp dụng phổ biến trên khắp cả nước", "bị thu hẹp trong phạm vi rất nhỏ"),
        ("mang lại kết quả chính xác", "cho ra số liệu chuẩn xác, tin cậy", "mang lại kết quả sai lệch"),
        ("được cộng đồng đánh giá rất tốt", "nhận nhiều phản hồi tích cực từ người dùng", "bị cộng đồng đánh giá rất kém"),
        ("an toàn tuyệt đối khi sử dụng lâu dài", "không gây rủi ro trong quá trình vận hành dài hạn", "tiềm ẩn nhiều nguy hiểm khi sử dụng lâu dài"),
        ("đảm bảo tính minh bạch và công khai", "rõ ràng, ai cũng có thể kiểm tra đối chiếu", "thiếu minh bạch và bị che giấu"),
    ]

    triplets: list[tuple[str, str, str]] = []
    for s_a, s_b in subjects_metrics:
        for p1, p2, neg in antonym_pairs:
            triplets.append((f"{s_a} {p1}.", f"{s_b} {p2}.", f"{s_a} {neg}."))
            triplets.append((f"{s_b} {p2}.", f"{s_a} {p1}.", f"{s_b} {neg}."))

    for q_a, q_b in qual_subjects:
        for p1, p2, neg in qual_antonyms:
            triplets.append((f"{q_a} {p1}.", f"{q_b} {p2}.", f"{q_a} {neg}."))
            triplets.append((f"{q_b} {p2}.", f"{q_a} {p1}.", f"{q_b} {neg}."))

    cond_items = [
        ("Sinh viên cần đăng ký trước ngày 15 tháng 9.", "Người học phải ghi danh sớm hơn mốc 15/9.", "Sinh viên cần đăng ký sau ngày 15 tháng 9."),
        ("Hành lý xách tay nặng tối đa bảy kilôgam.", "Trọng lượng túi mang lên khoang hành khách không quá 7 kg.", "Hành lý xách tay nặng tối thiểu bảy kilôgam."),
        ("Thí sinh phải có mặt trong phòng thi trước 7 giờ.", "Người dự thi cần đến địa điểm thi sớm hơn 7 giờ sáng.", "Thí sinh chỉ cần có mặt sau 7 giờ."),
        ("Khách hàng trả góp được hưởng lãi suất 0 phần trăm.", "Người mua trả dần không phải chịu tiền lãi.", "Khách hàng trả góp phải chịu lãi suất rất cao."),
        ("Cuộc họp ban điều hành diễn ra vào buổi sáng.", "Ban giám đốc họp bàn công việc đầu ngày.", "Cuộc họp ban điều hành diễn ra vào ban đêm."),
        ("Tòa nhà văn phòng nằm ở phía đông thành phố.", "Trụ sở công ty tọa lạc tại khu vực hướng đông đô thị.", "Tòa nhà văn phòng nằm ở phía tây thành phố."),
    ]
    action_antonyms = [
        ("Người dùng có thể hủy gói cước trước ngày gia hạn.", "Khách hàng được quyền chấm dứt thuê bao trước kỳ cước mới.", "Người dùng có thể đăng ký thêm gói cước trước ngày gia hạn."),
        ("Quản trị viên đã kích hoạt tính năng xác thực.", "Người quản lý hệ thống vừa bật chế độ bảo vệ tài khoản.", "Quản trị viên đã vô hiệu hóa tính năng xác thực."),
        ("Hệ thống cho phép thêm thành viên mới vào nhóm.", "Người dùng được quyền bổ sung tài khoản vào danh sách nhóm.", "Hệ thống yêu cầu xóa thành viên khỏi nhóm."),
        ("Hội đồng quyết định phê duyệt đề án nghiên cứu.", "Ban thẩm định đã thông qua kế hoạch thực hiện đề tài.", "Hội đồng quyết định bác bỏ đề án nghiên cứu."),
        ("Nhân viên được phép nạp thêm tiền vào thẻ nội bộ.", "Người lao động có thể chuyển tiền bổ sung vào thẻ chi tiêu.", "Nhân viên được phép rút toàn bộ tiền khỏi thẻ nội bộ."),
        ("Trình duyệt tự động mở rộng cửa sổ hiển thị.", "Phần mềm tự phóng to khung làm việc trên màn hình.", "Trình duyệt tự động thu nhỏ cửa sổ hiển thị."),
    ]
    action_subjects = [
        "Ban quản trị nền tảng", "Cơ quan cấp phép", "Phòng đào tạo",
        "Đơn vị tổ chức giải đấu", "Bộ phận nhân sự", "Hệ thống quản lý kho",
        "Trung tâm hỗ trợ kỹ thuật", "Quỹ đầu tư mạo hiểm",
        "Ứng dụng đặt vé", "Hiệp hội thương mại",
    ]
    action_flips = [
        ("đã phê duyệt hồ sơ đăng ký mới", "vừa thông qua toàn bộ đơn đăng ký mới", "đã từ chối hồ sơ đăng ký mới"),
        ("cho phép người tham gia rút lại yêu cầu", "đồng ý để thành viên hủy bỏ đề nghị", "cho phép người tham gia nộp thêm yêu cầu"),
        ("vừa mở khóa tài khoản của đối tác", "đã kích hoạt lại quyền truy cập cho đối tác", "vừa khóa vĩnh viễn tài khoản của đối tác"),
        ("quyết định nâng mức hỗ trợ tài chính", "chủ trương tăng thêm khoản kinh phí trợ giúp", "quyết định cắt giảm mức hỗ trợ tài chính"),
        ("bắt đầu triển khai kế hoạch mở rộng", "chính thức khởi động chương trình phát triển mới", "tạm dừng triển khai kế hoạch mở rộng"),
        ("khuyến khích nhân viên làm việc linh hoạt", "ủng hộ phương thức sắp xếp giờ làm chủ động", "cấm nhân viên làm việc linh hoạt"),
        ("cam kết rút ngắn thời gian xử lý hồ sơ", "bảo đảm giảm bớt số ngày chờ xét duyệt", "kéo dài thêm thời gian xử lý hồ sơ"),
        ("ghi nhận kết quả kiểm định đạt chuẩn", "xác nhận sản phẩm vượt qua bài đánh giá", "ghi nhận kết quả kiểm định không đạt chuẩn"),
    ]
    for subj in action_subjects:
        for p1, p2, neg in action_flips:
            triplets.append((f"{subj} {p1}.", f"{subj} {p2}.", f"{subj} {neg}."))
            triplets.append((f"{subj} {p2}.", f"{subj} {p1}.", f"{subj} {neg}."))

    triplets.extend(cond_items)
    triplets.extend(action_antonyms)
    rng.shuffle(triplets)
    return triplets[:target_count]


def build_dataset(
    out_csv: Path,
    eval_json: Path | None,
    xnli_limit: int,
    seed: int,
) -> Path:
    rng = random.Random(seed)
    forbidden = _load_forbidden_sentences(eval_json)

    sources = [
        ("vianli", collect_vianli_triplets()),
        ("xnli", collect_xnli_triplets(limit=xnli_limit)),
        ("role_reversal", generate_role_reversal_triplets(rng, target_count=3500)),
        ("negation", generate_negation_triplets(rng, target_count=1500)),
        ("antonym", generate_antonym_triplets(rng, target_count=1200)),
    ]

    kept: list[tuple[str, str, str]] = []
    seen_triplets: set[tuple[str, str, str]] = set()
    counts: dict[str, int] = defaultdict(int)
    by_source_gap: dict[str, list[float]] = defaultdict(list)

    for source_name, rows in sources:
        for s0, s1, s2 in rows:
            s0, s1, s2 = s0.strip(), s1.strip(), s2.strip()
            if not (s0 and s1 and s2):
                continue
            norms = (_norm(s0), _norm(s1), _norm(s2))
            if len(set(norms)) != 3:
                continue
            if any(item in forbidden for item in norms):
                continue
            if norms in seen_triplets:
                continue
            seen_triplets.add(norms)
            kept.append((s0, s1, s2))
            counts[source_name] += 1
            by_source_gap[source_name].append(lexical_gap(s0, s1, s2))

    rng.shuffle(kept)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["sent0", "sent1", "sent2"])
        writer.writerows(kept)

    validated_count = validate_file(out_csv)
    print(f"Wrote {validated_count} validated triplets to {out_csv}")
    for name, count in counts.items():
        gaps = by_source_gap[name]
        mean_gap = sum(gaps) / len(gaps) if gaps else 0.0
        print(f"  - {name}: {count} (mean lexical gap {mean_gap:+.3f})")
    return out_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-csv", type=Path, default=DEFAULT_OUT_CSV)
    parser.add_argument("--eval-json", type=Path, default=None)
    parser.add_argument("--xnli-limit", type=int, default=6000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_dataset(args.out_csv, args.eval_json, args.xnli_limit, args.seed)


if __name__ == "__main__":
    main()
