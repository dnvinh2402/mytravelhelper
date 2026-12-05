"""
app.py — Giao diện Streamlit cho MyTravelHelper.
Chạy: streamlit run app.py
"""

import pandas as pd
import streamlit as st

from nlp_models import (
    ASPECTS,
    INTENTS,
    MODEL_INFO,
    TOPICS,
    analyze_request,
    analyze_review,
    load_models,
)

st.set_page_config(page_title="MyTravelHelper", page_icon="✈️", layout="wide")

SAMPLE_REVIEWS = {
    "Khách sạn (EN, lẫn lộn)": (
        "The room was clean and spacious. Breakfast was delicious, "
        "but the price was too high and the receptionist was rude."
    ),
    "Resort (EN, tích cực)": (
        "Amazing stay! The staff were super friendly and the beach view from our room was stunning. "
        "Great value for money."
    ),
    "Homestay (VI)": (
        "Phòng hơi nhỏ nhưng sạch sẽ. Chủ nhà rất thân thiện, đồ ăn sáng ngon. "
        "Tuy nhiên giá hơi đắt so với chất lượng."
    ),
}

SAMPLE_REQUESTS = {
    "Đặt khách sạn": "Find me a cheap hotel in Paris from 12/20 to 12/25 for 2 adults under $100 per night",
    "Tìm chuyến bay": "I need a flight from Hanoi to Tokyo next week",
    "Gợi ý điểm đến": "What are the best attractions to visit in Rome for 3 days?",
    "Nhà hàng": "Recommend a good seafood restaurant near Da Nang beach",
}

SENTIMENT_ICON = {"positive": "😊", "neutral": "😐", "negative": "😞"}


@st.cache_resource(show_spinner="Đang tải model (lần đầu có thể mất vài phút)...")
def get_models(use_ner: bool):
    return load_models(use_ner=use_ner)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Cài đặt")
    threshold = st.slider("Ngưỡng tin cậy (aspect / topic)", 0.1, 0.9, 0.5, 0.05)
    use_ner = st.checkbox("Dùng model NER", value=True,
                          help="Tắt để tiết kiệm RAM; khi đó chỉ trích thực thể bằng regex.")
    with st.expander("Model đang dùng"):
        st.dataframe(pd.DataFrame(MODEL_INFO)[["model", "task", "languages", "size"]],
                     hide_index=True)
    with st.expander("Nhãn zero-shot"):
        st.write("**Aspects:**", ", ".join(ASPECTS))
        st.write("**Intents:**", ", ".join(INTENTS))
        st.write("**Topics:**", ", ".join(TOPICS))

models = get_models(use_ner)

st.title("✈️ MyTravelHelper")
st.caption("Trợ lý du lịch dùng model Hugging Face chạy local (transformers + CPU) và Streamlit.")

tab_review, tab_request, tab_batch = st.tabs(
    ["📝 Phân tích review", "💬 Yêu cầu người dùng", "📊 Phân tích nhiều review"]
)

# ---------------------------------------------------------------------------
# Tab 1: Review đơn lẻ
# ---------------------------------------------------------------------------
with tab_review:
    sample = st.selectbox("Chọn review mẫu", list(SAMPLE_REVIEWS), key="sample_review")
    review = st.text_area("Nhập review du lịch", SAMPLE_REVIEWS[sample], height=120)

    if st.button("Phân tích review", type="primary"):
        if not review.strip():
            st.warning("Vui lòng nhập review.")
        else:
            with st.spinner("Đang phân tích..."):
                res = analyze_review(models, review, threshold=threshold)

            ov = res["overall"]
            c1, c2 = st.columns(2)
            c1.metric("Cảm xúc tổng thể", f'{SENTIMENT_ICON[ov["label"]]} {ov["label"]}')
            c2.metric("Độ tin cậy", f'{ov["score"]:.2f}')

            st.subheader("Cảm xúc theo khía cạnh")
            if res["aspect_summary"]:
                summary = pd.DataFrame(res["aspect_summary"])
                summary["overall"] = summary["overall"].map(lambda s: f"{SENTIMENT_ICON[s]} {s}")
                st.dataframe(summary, hide_index=True, use_container_width=True)
                with st.expander("Chi tiết từng câu"):
                    st.dataframe(pd.DataFrame(res["aspects"]), hide_index=True,
                                 use_container_width=True)
            else:
                st.info("Không phát hiện khía cạnh nào vượt ngưỡng. Thử giảm ngưỡng ở sidebar.")

            st.subheader("Chủ đề được nhắc đến")
            if res["topics"]:
                topics = pd.DataFrame(res["topics"]).set_index("topic")
                st.bar_chart(topics["score"])
            else:
                st.info("Không phát hiện chủ đề nào vượt ngưỡng.")

# ---------------------------------------------------------------------------
# Tab 2: Yêu cầu người dùng
# ---------------------------------------------------------------------------
with tab_request:
    sample_r = st.selectbox("Chọn yêu cầu mẫu", list(SAMPLE_REQUESTS), key="sample_request")
    req = st.text_input("Nhập yêu cầu của bạn", SAMPLE_REQUESTS[sample_r])

    if st.button("Phân tích yêu cầu", type="primary"):
        if not req.strip():
            st.warning("Vui lòng nhập yêu cầu.")
        else:
            with st.spinner("Đang phân tích..."):
                res = analyze_request(models, req)

            it = res["intent"]
            c1, c2 = st.columns(2)
            c1.metric("Ý định", it["intent"])
            c2.metric("Độ tin cậy", f'{it["score"]:.2f}')
            st.bar_chart(pd.Series(it["all"], name="score"))

            st.subheader("Thực thể")
            if res["entities"]:
                st.dataframe(pd.DataFrame(res["entities"]), hide_index=True,
                             use_container_width=True)
            else:
                st.info("Không tìm thấy thực thể nào.")

# ---------------------------------------------------------------------------
# Tab 3: Nhiều review (tính năng mở rộng)
# ---------------------------------------------------------------------------
with tab_batch:
    st.write("Tải file CSV có cột `review`, hoặc dán mỗi review trên một dòng.")
    uploaded = st.file_uploader("File CSV", type="csv")
    pasted = st.text_area("Hoặc dán review (mỗi dòng một review)", height=120)

    if st.button("Phân tích tất cả", type="primary"):
        reviews = []
        if uploaded is not None:
            df_in = pd.read_csv(uploaded)
            if "review" not in df_in.columns:
                st.error("File CSV phải có cột 'review'.")
            else:
                reviews = df_in["review"].dropna().astype(str).tolist()
        reviews += [line.strip() for line in pasted.splitlines() if line.strip()]

        if not reviews:
            st.warning("Chưa có review nào.")
        else:
            rows, aspect_rows = [], []
            bar = st.progress(0.0)
            for i, r in enumerate(reviews):
                res = analyze_review(models, r, threshold=threshold)
                rows.append({
                    "review": r,
                    "sentiment": res["overall"]["label"],
                    "topics": ", ".join(t["topic"] for t in res["topics"]),
                })
                aspect_rows.extend(res["aspects"])
                bar.progress((i + 1) / len(reviews))

            df = pd.DataFrame(rows)
            st.dataframe(df, hide_index=True, use_container_width=True)

            c1, c2 = st.columns(2)
            with c1:
                st.subheader("Phân bố cảm xúc")
                st.bar_chart(df["sentiment"].value_counts())
            with c2:
                st.subheader("Cảm xúc theo khía cạnh")
                if aspect_rows:
                    pivot = (pd.DataFrame(aspect_rows)
                             .groupby(["aspect", "sentiment"]).size().unstack(fill_value=0))
                    st.bar_chart(pivot)

            st.download_button("Tải kết quả CSV", df.to_csv(index=False).encode("utf-8"),
                               "mytravelhelper_results.csv", "text/csv")
