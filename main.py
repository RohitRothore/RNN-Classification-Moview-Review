import re
import time
import streamlit as st

from tensorflow.keras.datasets import imdb
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

st.set_page_config(
    page_title="AI Movie Review Studio",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        'Get help': 'https://streamlit.io',
        'Report a bug': 'https://github.com/streamlit/streamlit/issues',
        'About': 'AI-powered movie review sentiment analyzer powered by Streamlit and TensorFlow'
    }
)

@st.cache_resource
def load_sentiment_model():
    return load_model("simple_rnn_imdb.h5")

@st.cache_data
def load_word_index():
    return imdb.get_word_index()

model = load_sentiment_model()
word_index = load_word_index()
MAX_LEN = 500

if "review" not in st.session_state:
    st.session_state.review = ""
if "analyzed" not in st.session_state:
    st.session_state.analyzed = False


def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", "", text)
    return text


VOCAB_SIZE = 10000

def preprocess_text(text):
    text = clean_text(text)
    words = text.split()

    encoded_review = []

    for word in words:
        index = word_index.get(word)

        # Unknown words
        if index is None:
            encoded_review.append(2)

        # Keep only words inside vocab size
        elif index + 3 < VOCAB_SIZE:
            encoded_review.append(index + 3)

        else:
            encoded_review.append(2)

    padded_review = pad_sequences(
        [encoded_review],
        maxlen=MAX_LEN
    )

    return padded_review


def predict_sentiment(text):
    processed_text = preprocess_text(text)
    prediction = model.predict(processed_text, verbose=0)
    score = float(prediction[0][0])
    sentiment = "Positive" if score >= 0.5 else "Negative"
    confidence = score if score >= 0.5 else 1 - score
    return sentiment, confidence, score


def set_sample_review(text):
    st.session_state.review = text
    st.session_state.analyzed = False
    st.experimental_rerun()


st.markdown(
    """
    <style>
    footer { visibility: hidden; }
    header { visibility: hidden; }

    .stApp {
        background:
            radial-gradient(circle at top left, rgba(56, 189, 248, 0.18) 0%, transparent 20%),
            radial-gradient(circle at bottom right, rgba(168, 85, 247, 0.15) 0%, transparent 18%),
            linear-gradient(135deg, #020617 0%, #0f172a 100%);
        color: #e2e8f0;
    }

    .main-container {
        max-width: 1300px;
        margin: auto;
        padding: 32px;
        margin-top: -100px;
    }

    .hero-card, .info-card, .result-card, .metric-card {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(18px);
        border-radius: 28px;
        box-shadow: 0 18px 45px rgba(15,23,42,0.24);
    }

    .hero-card {
        padding: 32px;
    }

    .gradient-text {
        font-size: clamp(2rem, 4vw, 4.4rem);
        font-weight: 700;
        line-height: 1;
        background: linear-gradient(90deg, #60a5fa, #a78bfa, #fb7185);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.6rem;
    }

    .subtitle {
        color: #cbd5e1;
        font-size: 1.05rem;
        line-height: 1.8;
        max-width: 860px;
    }

    .stTextArea textarea {
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        background: rgba(15,23,42,0.95) !important;
        color: #e2e8f0 !important;
        padding: 22px !important;
        font-size: 17px !important;
        min-height: 260px !important;
    }
    
        .stTextArea {
        border-radius: 24px !important;
        border: 1px solid rgba(148, 163, 184, 0.22) !important;
        background: rgba(15,23,42,0.95) !important;
        color: #e2e8f0 !important;
        padding: 22px !important;
        font-size: 17px !important;
        min-height: 260px !important;
    }

    .stTextArea textarea:focus {
        border-color: rgba(124, 58, 237, 0.8) !important;
        box-shadow: 0 0 24px rgba(124,58,237,0.24) !important;
    }

    .stButton button {
        width: 100%;
        border: none;
        border-radius: 18px;
        padding: 16px 22px;
        font-size: 17px;
        font-weight: 700;
        color: white;
        transition: transform 0.25s ease, box-shadow 0.25s ease;
        background: linear-gradient(90deg, #2563eb, #7c3aed);
        box-shadow: 0 12px 30px rgba(124,58,237,0.25);
    }

    .stButton button:hover {
        transform: translateY(-2px);
        box-shadow: 0 16px 34px rgba(124,58,237,0.35);
    }

    .result-card {
        padding: 28px;
        margin-top: 32px;
        border-radius: 26px;
        margin-bottom: 24px;
    }

    .result-title {
        font-size: 2.4rem;
        font-weight: 800;
        margin-bottom: 0.4rem;
    }

    .result-text {
        color: #cbd5e1;
        font-size: 1.05rem;
        line-height: 1.75;
        margin-bottom: 20px;
    }

    .metric-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 20px;
    }

    .metric-card {
        padding: 24px;
        min-height: 132px;
    }

    .metric-title { color: #94a3b8; font-size: 0.95rem; margin-bottom: 12px; }
    .metric-value { font-size: 2rem; font-weight: 800; }

    .info-card {
        padding: 24px;
        min-height: 320px;
    }

    .info-list {
        color: #cbd5e1;
        padding-left: 18px;
        margin-top: 16px;
    }

    .info-list li { margin-bottom: 12px; }

    .footer { text-align: center; margin-top: 44px; color: #94a3b8; font-size: 0.95rem; }

    @media (max-width: 900px) {
        .metric-grid { grid-template-columns: 1fr; }
    }
    @media (max-width: 760px) {
        .main-container { padding: 22px 14px 40px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="main-container">
        <div class="hero-card">
            <div class="gradient-text">🎬 AI Movie Review Sentiment Studio</div>
            <div class="subtitle">
                Paste any movie review and get a polished sentiment score in seconds. The RNN model is trained for movie-language and gives you clear insights across tone, confidence, and prediction strength.
            </div>
        </div>
    """,
    unsafe_allow_html=True,
)

left_col, right_col = st.columns([1.2, 0.9], gap="large")

with left_col:
    st.markdown("### ✍ Share your review")
    review = st.text_area(
        "",
        value=st.session_state.review,
        placeholder="Type or paste a movie review here...",
        key="review",
        height=280,
    )

    analyze_col, clear_col = st.columns([3, 1])
    with analyze_col:
        analyze = st.button("🚀 Analyze sentiment", use_container_width=True, key="analyze_button")
    if analyze:
        st.session_state.analyzed = True

with right_col:
    st.markdown("### 🤖 AI Insights")
    st.markdown(
        """
        <div class="info-card">
            <strong>Why this experience feels great</strong>
            <ul class="info-list">
                <li>Fast sentiment scoring with clean results and clear tone labels.</li>
                <li>Designed for movie reviews: the model is tuned for story, acting, and tone.</li>
                <li>Easy-to-use interface with example inputs and polished visual feedback.</li>
            </ul>
            <strong>How it works</strong>
            <ul class="info-list">
                <li>The text is cleaned and encoded for an RNN model trained on IMDB reviews.</li>
                <li>Prediction is returned as positive or negative sentiment with confidence.</li>
                <li>Output includes both a friendly summary and detailed scores.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

if st.session_state.analyzed:
    if not review.strip():
        st.warning("⚠ Please enter a movie review before analyzing.")
    else:
        with st.spinner("Analyzing sentiment..."):
            time.sleep(0.8)
            sentiment, confidence, score = predict_sentiment(review)

        sentiment_color = "#22c55e" if sentiment == "Positive" else "#f97316"
        sentiment_text = (
            "This review shows a confident positive tone, with upbeat feedback and praise for the movie." 
            if sentiment == "Positive"
            else "This review shows a negative tone, highlighting issues or disappointment in the movie."
        )

        st.markdown(
            f"""
            <div class="result-card" style="border-color: {sentiment_color};">
                <div class="result-title">{ '✅ Positive Review' if sentiment == 'Positive' else '❌ Negative Review' }</div>
                <div class="result-text">{sentiment_text}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            f"""
            <div class="metric-grid">
                <div class="metric-card">
                    <div class="metric-title">Confidence</div>
                    <div class="metric-value">{confidence:.0%}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Raw Model Score</div>
                    <div class="metric-value">{score:.4f}</div>
                </div>
                <div class="metric-card">
                    <div class="metric-title">Prediction</div>
                    <div class="metric-value">{sentiment}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown("<br>", unsafe_allow_html=True)
        st.progress(float(confidence))
else:
    st.markdown(
        """
        <div class="result-card">
            <div class="result-title">Ready when you are</div>
            <div class="result-text">Enter a movie review to see sentiment insights, score strength, and a confident prediction summary.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="footer">Built with ❤️ using TensorFlow and Streamlit — optimized for speed, clarity, and ease of use.</div>
    </div>
    """,
    unsafe_allow_html=True,
)
