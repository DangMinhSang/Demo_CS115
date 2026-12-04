"""Khởi chạy bằng: python -m streamlit run app.py"""
import streamlit as st

from sections import render_comparison_section, render_process_section


st.set_page_config(
    page_title="Minh họa PhoBERT + SimCSE",
    page_icon="🧭",
    layout="wide",
)

st.markdown("""
<style>
:root {
  --ink: #132f4c;
  --blue: #2157a5;
  --teal: #0e746b;
  --soft: #edf4fa;
  --line: #d6e1eb;
}
.stApp { background: #ffffff; color: var(--ink); }
.block-container { max-width: 1220px; padding-top: 2.2rem; padding-bottom: 3rem; }
h1 {
  color: var(--ink);
  font-family: Georgia, "Times New Roman", serif;
  font-size: clamp(2.15rem, 5vw, 3.65rem);
  font-weight: 500;
  letter-spacing: -.04em;
}
h2, h3, h4 { color: var(--ink); }
[data-testid="stTabs"] [role="tab"] {
  min-height: 3.15rem;
  padding: .7rem 1rem;
  font-size: 1rem;
}
[data-testid="stForm"], [data-testid="stExpander"], [data-testid="stVerticalBlockBorderWrapper"] {
  border-color: var(--line);
}
[data-testid="stFormSubmitButton"] button, div.stButton > button {
  min-height: 2.8rem;
}
.pipeline {
  display: grid;
  grid-template-columns: repeat(11, auto);
  align-items: center;
  justify-content: space-between;
  gap: .45rem;
  margin: 1rem 0 1.4rem;
  padding: 1rem;
  border: 1px solid var(--line);
  border-radius: .8rem;
  background: linear-gradient(135deg, #f7fbff, #edf4fa);
}
.pipeline div {
  display: flex;
  align-items: center;
  gap: .45rem;
  min-width: 0;
}
.pipeline b {
  display: grid;
  place-items: center;
  flex: 0 0 1.8rem;
  width: 1.8rem;
  height: 1.8rem;
  border-radius: 50%;
  background: var(--blue);
  color: #fff;
}
.pipeline span { font-weight: 600; }
.pipeline i { color: var(--teal); font-style: normal; font-size: 1.25rem; }
.tokens {
  display: flex;
  flex-wrap: wrap;
  gap: .45rem;
  margin: .4rem 0 .2rem;
}
.token {
  display: inline-flex;
  align-items: baseline;
  gap: .4rem;
  padding: .38rem .55rem;
  border: 1px solid var(--line);
  border-radius: .55rem;
  background: var(--soft);
  font-family: ui-monospace, SFMono-Regular, Consolas, monospace;
}
.token small { color: #60768b; }
.neighbors { display: flex; flex-direction: column; gap: .35rem; margin: .4rem 0 .8rem; }
.neighbor { display: grid; grid-template-columns: .9rem 7.5rem 1fr 8rem 3rem; align-items: center; gap: .6rem; font-size: .92rem; }
.neighbor .dot { width: .7rem; height: .7rem; border-radius: 50%; }
.neighbor .ntopic { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; font-weight: 600; }
.neighbor .ntext { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.neighbor .nbar { background: #edf2f7; border-radius: 999px; height: .5rem; overflow: hidden; }
.neighbor .nbar > span { display: block; height: 100%; background: var(--teal); }
.neighbor .nscore { text-align: right; font-variant-numeric: tabular-nums; }
.angle-scale { margin: .2rem 0 1rem; max-width: 520px; }
.angle-track { position: relative; height: .5rem; border-radius: 999px;
  background: linear-gradient(90deg, #2da44e 0%, #c8d3de 50%, #cf222e 100%); }
.angle-ptr { position: absolute; top: -.3rem; width: .2rem; height: 1.1rem;
  background: #132f4c; border-radius: 2px; transform: translateX(-50%); }
.angle-ticks { display: flex; justify-content: space-between; margin-top: .3rem;
  font-size: .8rem; color: #60768b; }
.angle-ticks span:nth-child(2) { text-align: center; }
.angle-ticks span:last-child { text-align: right; }
@media (max-width: 640px) { .neighbor { grid-template-columns: .9rem 5.5rem 1fr 5rem 2.6rem; font-size: .84rem; } }
button:focus-visible, textarea:focus-visible, input:focus-visible {
  outline: 3px solid var(--teal);
  outline-offset: 3px;
}
@media (max-width: 900px) {
  .pipeline {
    grid-template-columns: 1fr;
    justify-items: start;
  }
  .pipeline i { transform: rotate(90deg); margin-left: .55rem; }
}
@media (max-width: 640px) {
  .block-container { padding: 1.2rem .9rem 2rem; }
  [data-testid="stTabs"] [role="tab"] { font-size: .88rem; padding: .6rem .45rem; }
}
</style>
""", unsafe_allow_html=True)

st.title("Minh họa độ tương đồng ngữ nghĩa tiếng Việt")
st.write(
    "Ứng dụng học thuật sử dụng PhoBERT và SimCSE để minh họa quy trình xử lý "
    "và so sánh độ tương đồng giữa các câu tiếng Việt."
)
st.caption(
    "Dữ liệu trung gian và điểm số đều được lấy từ lần suy luận thực tế; "
    "mô hình chỉ được tải khi người dùng bắt đầu thực hiện."
)

process_tab, comparison_tab = st.tabs([
    "5.1. Minh họa quá trình thực hiện",
    "5.2. So sánh độ tương đồng giữa các câu",
])

with process_tab:
    render_process_section()

with comparison_tab:
    render_comparison_section()

st.divider()
st.caption(
    "PhoBERT mã hóa ngữ cảnh · SimCSE tạo embedding câu · "
    "cosine đo mức gần nhau về hướng của hai vector"
)
