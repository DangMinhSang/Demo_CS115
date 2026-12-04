"""Hai phần trình diễn chính của ứng dụng Streamlit."""
import html
import logging
import re

import numpy as np
import pandas as pd
import streamlit as st

import inference
from inference import (
    MAX_PAIRS,
    MODELS,
    compare_sentence_pairs,
    compare_sentences,
    validate_pair,
    validate_pairs,
)
from visuals import angle_degrees, angle_scale_html, angle_svg, neighbor_rows_html


MODEL_LABELS = {
    "sup": "SimCSE có giám sát",
    "unsup": "SimCSE không giám sát",
}

DEFAULT_PAIRS = [
    {
        "Câu thứ nhất": "Thành phố Hồ Chí Minh hôm nay có mưa lớn.",
        "Câu thứ hai": "Hôm nay, TP. Hồ Chí Minh xuất hiện mưa to.",
    },
    {
        "Câu thứ nhất": "Việc quyên góp từ thiện cần được công khai minh bạch.",
        "Câu thứ hai": "Các khoản ủng hộ nên được báo cáo rõ ràng cho cộng đồng.",
    },
    {
        "Câu thứ nhất": "Đội tuyển Việt Nam đánh bại Thái Lan.",
        "Câu thứ hai": "Đội tuyển Việt Nam bị Thái Lan đánh bại.",
    },
    {
        "Câu thứ nhất": "Bệnh nhân đang được điều trị tại bệnh viện.",
        "Câu thứ hai": "Giá cà phê tăng mạnh trên thị trường thế giới.",
    },
]


def _pipeline_overview():
    st.markdown(
        """
        <div class="pipeline" aria-label="Sáu bước xử lý">
          <div><b>1</b><span>Hai câu đầu vào</span></div><i>→</i>
          <div><b>2</b><span>Tách từ PyVi</span></div><i>→</i>
          <div><b>3</b><span>Token PhoBERT</span></div><i>→</i>
          <div><b>4</b><span>Embedding SimCSE</span></div><i>→</i>
          <div><b>5</b><span>Cosine</span></div><i>→</i>
          <div><b>6</b><span>Kết quả</span></div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _token_markup(tokens: tuple[str, ...], token_ids: tuple[int, ...]) -> str:
    items = []
    for token, token_id in zip(tokens, token_ids):
        items.append(
            '<span class="token">'
            f"<strong>{html.escape(token)}</strong><small>ID {token_id}</small>"
            "</span>"
        )
    return '<div class="tokens">' + "".join(items) + "</div>"


def _scale_position(score: float) -> int:
    return int(round((float(score) + 1.0) * 50.0))


def _word_overlap(left: str, right: str) -> float:
    left_words = set(re.findall(r"\w+", left.lower(), flags=re.UNICODE))
    right_words = set(re.findall(r"\w+", right.lower(), flags=re.UNICODE))
    union = left_words | right_words
    return len(left_words & right_words) / len(union) if union else 0.0


def _explain_score(left: str, right: str, score: float) -> str:
    overlap = _word_overlap(left, right)
    if score >= 0.75 and overlap < 0.35:
        return (
            "Điểm cao dù hai câu ít trùng từ bề mặt. Biểu diễn SimCSE đang đặt "
            "hai cách diễn đạt tương đối gần nhau."
        )
    if score >= 0.75:
        return "Hai embedding gần cùng hướng; nội dung và các dấu hiệu ngôn ngữ có độ tương đồng cao."
    if score < 0.45 and overlap >= 0.45:
        return (
            "Hai câu dùng nhiều từ giống nhau nhưng embedding không quá gần. "
            "Vai trò, trật tự hoặc ngữ cảnh có thể làm thay đổi ý nghĩa."
        )
    if score < 0.25:
        return "Hai embedding cách xa nhau; nội dung được mô hình xem là ít liên quan."
    return "Hai câu có một phần liên hệ, nhưng biểu diễn của chúng chưa thật sự gần nhau."


def _render_score(score: float, left: str, right: str):
    score_col, scale_col = st.columns([1, 2])
    score_col.metric("Điểm cosine", f"{score:.4f}")
    with scale_col:
        position = _scale_position(score)
        st.markdown("**Vị trí trên thang cosine**")
        st.progress(position, text=f"{position}/100 trên thang hiển thị")
    st.info(_explain_score(left, right, score))
    st.caption(
        "Thanh 0–100 chỉ là phép đổi tuyến tính từ cosine [-1, 1] để dễ quan sát; "
        "đây không phải xác suất hay phần trăm chính xác."
    )


def _render_neighbors(snapshot: dict, left: str, right: str):
    neighbors = snapshot.get("neighbors")
    error = snapshot.get("neighbors_error")
    if error:
        st.caption("Không tra được câu gần nhất trong thư viện mẫu.")
        with st.expander("Chi tiết kỹ thuật"):
            st.text(error)
    if not neighbors:
        return
    st.markdown(
        f"**Các câu gần nhất trong thư viện {len(inference.CORPUS_TEXTS)} câu mẫu**"
    )
    for index, sentence in enumerate((left, right)):
        position = "nhất" if index == 0 else "hai"
        st.markdown(f"**Câu thứ {position}:**")
        st.write(sentence)
        rows = neighbors[index] if index < len(neighbors) else ()
        if not rows:
            st.caption(
                f"Chưa có câu lân cận cho câu này trong thư viện "
                f"{len(inference.CORPUS_TEXTS)} câu mẫu."
            )
            continue
        st.markdown(neighbor_rows_html(rows), unsafe_allow_html=True)
        if rows[0].score < inference.NEIGHBOR_MIN_SCORE:
            st.caption(
                f"5 câu trên là gần nhất trong {len(inference.CORPUS_TEXTS)} câu mẫu, "
                "nhưng điểm vẫn còn thấp."
            )


def _render_process_result(snapshot: dict):
    result = snapshot["result"]
    left, right = snapshot["inputs"]

    with st.container(border=True):
        st.markdown("#### Bước 1 · Ghi nhận hai câu đầu vào")
        col_a, col_b = st.columns(2)
        col_a.markdown("**Câu thứ nhất**")
        col_a.write(left)
        col_b.markdown("**Câu thứ hai**")
        col_b.write(right)

    with st.container(border=True):
        st.markdown("#### Bước 2 · Tách từ tiếng Việt bằng PyVi")
        st.write(
            "PyVi nối các tiếng thuộc cùng một từ bằng dấu gạch dưới. "
            "Hai chuỗi dưới đây là đầu vào văn bản thật được chuyển cho mô hình."
        )
        col_a, col_b = st.columns(2)
        col_a.code(result.segmented[0], language=None, wrap_lines=True)
        col_b.code(result.segmented[1], language=None, wrap_lines=True)

    with st.container(border=True):
        st.markdown("#### Bước 3 · Token hóa theo PhoBERT")
        st.write(
            "Tokenizer của checkpoint chuyển chuỗi đã tách từ thành token con và ID từ điển. "
            "Các giá trị hiển thị được lấy trực tiếp từ tokenizer đang chạy."
        )
        col_a, col_b = st.columns(2)
        for column, label, tokens, token_ids in (
            (col_a, "Câu thứ nhất", result.tokens[0], result.token_ids[0]),
            (col_b, "Câu thứ hai", result.tokens[1], result.token_ids[1]),
        ):
            with column:
                st.markdown(f"**{label} · {len(token_ids)} token**")
                if tokens:
                    st.markdown(_token_markup(tokens, token_ids), unsafe_allow_html=True)
                elif token_ids:
                    st.code(" ".join(map(str, token_ids)), language=None, wrap_lines=True)
                else:
                    st.warning("Checkpoint không cung cấp token qua giao diện công khai.")

    with st.container(border=True):
        st.markdown("#### Bước 4 · Tạo biểu diễn câu bằng PhoBERT + SimCSE")
        vector_a = np.asarray(result.embeddings[0])
        vector_b = np.asarray(result.embeddings[1])
        preview_size = min(16, len(vector_a))
        st.write(
            f"Mỗi câu được ánh xạ thành vector {len(vector_a)} chiều. "
            f"Biểu đồ chỉ trình bày {preview_size} chiều đầu của hai embedding thật đã chuẩn hóa L2."
        )
        preview = pd.DataFrame({
            "Chiều": [f"d{i + 1}" for i in range(preview_size)],
            "Câu thứ nhất": vector_a[:preview_size],
            "Câu thứ hai": vector_b[:preview_size],
        }).set_index("Chiều")
        st.bar_chart(preview, height=300)
        with st.expander("Xem giá trị vector đang minh họa"):
            st.dataframe(
                preview.reset_index(),
                hide_index=True,
                width="stretch",
                column_config={
                    "Câu thứ nhất": st.column_config.NumberColumn(format="%.6f"),
                    "Câu thứ hai": st.column_config.NumberColumn(format="%.6f"),
                },
            )

    with st.container(border=True):
        st.markdown("#### Bước 5 · Tính độ tương đồng cosine")
        denominator = result.raw_norms[0] * result.raw_norms[1]
        st.latex(
            r"\operatorname{cosine}(A,B)="
            r"\frac{A\cdot B}{\lVert A\rVert\lVert B\rVert}"
        )
        st.code(
            f"{result.raw_dot_product:.6f} / "
            f"({result.raw_norms[0]:.6f} × {result.raw_norms[1]:.6f}) "
            f"= {result.score:.6f}",
            language=None,
        )
        degrees = angle_degrees(vector_a, vector_b)
        st.markdown(angle_svg(degrees, result.score), unsafe_allow_html=True)
        st.caption(
            f"Hai câu lệch nhau {degrees:.0f}°. Cùng hướng 0° = cùng nghĩa; "
            "90° = không liên quan; 180° = trái nghĩa. Đây là góc thật giữa hai "
            "vector 768 chiều, không phải hình minh họa."
        )
        st.markdown(angle_scale_html(degrees), unsafe_allow_html=True)
        if degrees < 5:
            st.info(
                "Hai mũi tên gần như chồng khít lên nhau vì hai câu gần như cùng hướng "
                "— đây chính là điều cần thấy, không phải lỗi hình."
            )
        elif degrees > 175:
            st.info("Hai mũi tên ngược chiều nhau: mô hình xem hai câu là trái nghĩa.")
        contribution_size = min(12, len(vector_a))
        contribution = pd.DataFrame({
            "Chiều": [f"d{i + 1}" for i in range(contribution_size)],
            "A": vector_a[:contribution_size],
            "B": vector_b[:contribution_size],
            "A × B": vector_a[:contribution_size] * vector_b[:contribution_size],
        })
        with st.expander("Xem tích thành phần ở các chiều đầu"):
            st.dataframe(
                contribution,
                hide_index=True,
                width="stretch",
                column_config={
                    "A": st.column_config.NumberColumn(format="%.6f"),
                    "B": st.column_config.NumberColumn(format="%.6f"),
                    "A × B": st.column_config.NumberColumn(format="%.6f"),
                },
            )
            st.caption("Cosine cuối cùng sử dụng toàn bộ các chiều, không chỉ phần đang hiển thị.")

    with st.container(border=True):
        st.markdown("#### Bước 6 · Đọc kết quả")
        _render_neighbors(snapshot, left, right)
        _render_score(result.score, left, right)
        st.caption(
            f"Mô hình: {MODEL_LABELS[snapshot['model_key']]} · "
            f"thời gian: {result.elapsed:.2f} giây · "
            f"giới hạn: {result.max_seq_length} token mỗi câu."
        )


def render_process_section():
    st.header("5.1. Minh họa quá trình thực hiện")
    st.write(
        "Theo dõi dữ liệu thật đi qua từng giai đoạn của hệ thống, "
        "từ hai câu tiếng Việt đến điểm cosine cuối cùng."
    )
    _pipeline_overview()

    with st.form("process_form"):
        model_key = st.selectbox(
            "Chọn mô hình minh họa",
            options=list(MODELS),
            format_func=lambda key: MODEL_LABELS[key],
        )
        col_a, col_b = st.columns(2)
        left = col_a.text_area(
            "Câu thứ nhất",
            "Việc kêu gọi từ thiện cần minh bạch.",
            key="process_left",
            max_chars=2000,
            height=120,
        )
        right = col_b.text_area(
            "Câu thứ hai",
            "Các khoản quyên góp phải được công khai rõ ràng.",
            key="process_right",
            max_chars=2000,
            height=120,
        )
        submitted = st.form_submit_button("Thực hiện và minh họa", type="primary")

    if submitted:
        st.session_state.pop("process_result", None)
        try:
            inputs = validate_pair(left, right)
            with st.spinner(
                "Đang tách từ, tạo token, tính embedding và tra câu gần nhất…"
            ):
                result = compare_sentences(model_key, *inputs)
                try:
                    neighbors = inference.nearest_neighbors(
                        model_key, list(inputs), top_k=inference.NEIGHBOR_TOP_K,
                    )
                    neighbors_error = None
                except Exception as exc:
                    logging.getLogger(__name__).exception("Neighbour lookup failed")
                    neighbors, neighbors_error = None, f"{type(exc).__name__}: {exc}"
        except ValueError as exc:
            st.error(str(exc))
        except Exception as exc:
            logging.getLogger(__name__).exception("Process demonstration failed")
            st.error("Không thể chạy mô hình. Hãy kiểm tra Internet, dung lượng đĩa và RAM.")
            with st.expander("Chi tiết kỹ thuật"):
                st.text(f"{type(exc).__name__}: {exc}")
        else:
            st.session_state["process_result"] = {
                "inputs": inputs,
                "model_key": model_key,
                "result": result,
                "neighbors": neighbors,
                "neighbors_error": neighbors_error,
            }

    if "process_result" in st.session_state:
        _render_process_result(st.session_state["process_result"])
    else:
        st.caption("Kết quả của sáu bước sẽ xuất hiện sau khi nhấn “Thực hiện và minh họa”.")


def _editor_records(editor_value) -> list[dict]:
    if hasattr(editor_value, "to_dict"):
        return editor_value.to_dict("records")
    return list(editor_value)


def _run_comparison(pairs: list[tuple[str, str]], selected_models: list[str]) -> dict:
    snapshot = {"inputs": tuple(pairs), "outputs": {}, "errors": {}}
    for model_key in selected_models:
        try:
            with st.spinner(f"{MODEL_LABELS[model_key]} đang mã hóa {len(pairs)} cặp câu…"):
                snapshot["outputs"][model_key] = compare_sentence_pairs(model_key, pairs)
        except Exception as exc:
            logging.getLogger(__name__).exception("Comparison failed for %s", model_key)
            snapshot["errors"][model_key] = f"{type(exc).__name__}: {exc}"
    return snapshot


def _render_comparison_result(snapshot: dict):
    st.subheader("Kết quả so sánh")
    pairs = snapshot["inputs"]

    table_rows = []
    chart_rows = []
    for index, (left, right) in enumerate(pairs, start=1):
        row = {
            "Cặp": index,
            "Câu thứ nhất": left,
            "Câu thứ hai": right,
        }
        for model_key, result in snapshot["outputs"].items():
            score = result.pairs[index - 1].score
            row[MODEL_LABELS[model_key]] = score
            chart_rows.append({
                "Cặp câu": f"Cặp {index}",
                "Mô hình": MODEL_LABELS[model_key],
                "Cosine": score,
            })
        table_rows.append(row)

    if chart_rows:
        chart = pd.DataFrame(chart_rows)
        st.bar_chart(
            chart,
            x="Cặp câu",
            y="Cosine",
            color="Mô hình",
            stack=False,
            height=330,
        )
        score_columns = {
            MODEL_LABELS[key]: st.column_config.NumberColumn(format="%.4f")
            for key in snapshot["outputs"]
        }
        st.dataframe(
            table_rows,
            hide_index=True,
            width="stretch",
            column_config=score_columns,
        )

        st.markdown("#### Giải thích từng cặp")
        for index, (left, right) in enumerate(pairs, start=1):
            with st.expander(f"Cặp {index}"):
                st.write("**Câu thứ nhất:**", left)
                st.write("**Câu thứ hai:**", right)
                for model_key, result in snapshot["outputs"].items():
                    score = result.pairs[index - 1].score
                    st.markdown(f"**{MODEL_LABELS[model_key]} · {score:.4f}**")
                    st.write(_explain_score(left, right, score))
        st.caption(
            "Nhận xét mô tả dựa trên điểm cosine và mức trùng từ bề mặt; "
            "không được xem là lời giải thích attention hay nội suy nội bộ của mô hình."
        )

    for model_key, message in snapshot["errors"].items():
        st.error(f"{MODEL_LABELS[model_key]} không chạy được: {message}")


def render_comparison_section():
    st.header("5.2. So sánh độ tương đồng giữa các câu")
    st.write(
        "Nhập nhiều cặp câu, chạy cùng một lần và đối chiếu kết quả giữa "
        "SimCSE có giám sát và không giám sát."
    )

    selected_models = st.multiselect(
        "Chọn mô hình cần so sánh",
        options=list(MODELS),
        default=list(MODELS),
        format_func=lambda key: MODEL_LABELS[key],
    )
    editor_value = st.data_editor(
        DEFAULT_PAIRS,
        key="comparison_editor",
        num_rows="dynamic",
        hide_index=True,
        width="stretch",
        column_config={
            "Câu thứ nhất": st.column_config.TextColumn(required=True, max_chars=2000),
            "Câu thứ hai": st.column_config.TextColumn(required=True, max_chars=2000),
        },
    )
    st.caption(
        f"Có thể sửa, thêm hoặc xóa dòng; tối đa {MAX_PAIRS} cặp trong mỗi lần thực hiện."
    )
    submitted = st.button("Tính và so sánh", type="primary")

    if submitted:
        st.session_state.pop("comparison_result", None)
        try:
            if not selected_models:
                raise ValueError("Chọn ít nhất một mô hình.")
            records = [
                row for row in _editor_records(editor_value)
                if str(row.get("Câu thứ nhất", "")).strip()
                or str(row.get("Câu thứ hai", "")).strip()
            ]
            pairs = [
                (str(row.get("Câu thứ nhất", "")), str(row.get("Câu thứ hai", "")))
                for row in records
            ]
            pairs = validate_pairs(pairs)
        except ValueError as exc:
            st.error(str(exc))
        else:
            snapshot = _run_comparison(pairs, selected_models)
            st.session_state["comparison_result"] = snapshot

    if "comparison_result" in st.session_state:
        _render_comparison_result(st.session_state["comparison_result"])
    else:
        st.caption("Biểu đồ và bảng đối chiếu sẽ xuất hiện sau khi nhấn “Tính và so sánh”.")
