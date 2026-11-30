
import streamlit as st
import numpy as np
import pickle
import re
import nltk

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Fake News Detection - GRU",
    page_icon="📰",
    layout="wide"
)


# ==========================================
# 2. DOWNLOAD NLTK DATA
# ==========================================

@st.cache_resource
def load_nltk_resources():

    packages = [
        "stopwords",
        "punkt",
        "punkt_tab",
        "wordnet",
        "omw-1.4"
    ]

    for package in packages:
        nltk.download(package, quiet=True)

    return (
        set(stopwords.words("english")),
        WordNetLemmatizer()
    )


stop_words, lemmatizer = load_nltk_resources()


# ==========================================
# 3. TEXT PREPROCESSING
# ==========================================

def clean_text(text):

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    tokens = word_tokenize(text)

    tokens = [
        word for word in tokens
        if word.lower() not in stop_words
    ]

    text = " ".join(tokens)

    text = " ".join([
        lemmatizer.lemmatize(word)
        for word in text.split()
    ])

    return text


# ==========================================
# 4. LOAD TRAINED GRU MODEL
# ==========================================

@st.cache_resource
def load_gru_model():

    model = load_model(
        "GRU_model.keras",
        compile=False
    )

    with open("tokenizer.pkl", "rb") as file:
        tokenizer = pickle.load(file)

    return model, tokenizer


try:

    model, tokenizer = load_gru_model()

except Exception as e:

    st.error(f"GRU Model Loading Error: {e}")
    st.stop()


# ==========================================
# 5. PREDICTION FUNCTION
# ==========================================

def predict_news(news):

    cleaned_text = clean_text(news)

    if not cleaned_text.strip():
        raise ValueError("Please enter meaningful news text.")

    sequence = tokenizer.texts_to_sequences(
        [cleaned_text]
    )

    padded_sequence = pad_sequences(
        sequence,
        maxlen=500,
        padding="post",
        truncating="post"
    )

    prediction = model.predict(
        padded_sequence,
        verbose=0
    )

    probability = float(
        np.asarray(prediction).reshape(-1)[0]
    )

    if probability >= 0.5:

        result = "Real News"
        confidence = probability * 100

    else:

        result = "Fake News"
        confidence = (1 - probability) * 100

    return result, confidence


# ==========================================
# 6. APPLICATION TITLE
# ==========================================

st.title("📰 Real and Fake News Classification")

st.markdown(
    """
    ### NLP and Deep Learning Project

    This application uses a trained **GRU (Gated Recurrent Unit)**
    model to classify news articles into Fake News or Real News.
    """
)

st.divider()


# ==========================================
# 7. SIDEBAR
# ==========================================

st.sidebar.title("About Project")

st.sidebar.write(
    """
    **Model:** GRU

    **Embedding:** 100 Dimensions

    **GRU Units:** 128 and 64

    **Optimizer:** Adam

    **Loss:** Binary Crossentropy

    **Output:** Sigmoid

    **Reported Accuracy:** 99%
    """
)

st.sidebar.success("GRU model loaded successfully")


# ==========================================
# 8. USER INPUT
# ==========================================

st.subheader("Enter News Details")

title = st.text_input(
    "News Headline",
    placeholder="Enter news headline..."
)

article = st.text_area(
    "News Article",
    placeholder="Paste your complete news article here...",
    height=200
)


# ==========================================
# 9. PREDICTION
# ==========================================

if st.button("🔍 Predict News", use_container_width=True):

    news = title + " " + article

    if not news.strip():

        st.warning(
            "Please enter a news headline or article."
        )

    else:

        try:

            with st.spinner("Analyzing news using GRU..."):

                result, confidence = predict_news(news)

            st.divider()

            st.subheader("Prediction Result")

            if result == "Real News":

                st.success("✅ Real News")

            else:

                st.error("🚨 Fake News")

            st.metric(
                label="Prediction Confidence",
                value=f"{confidence:.2f}%"
            )

            st.progress(
                min(max(confidence / 100, 0.0), 1.0)
            )

            st.info(
                "Prediction generated using your trained GRU model."
            )

        except Exception as e:

            st.error(f"Prediction failed: {e}")


# ==========================================
# 10. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    **Developed using:**

    Python | NLP | NLTK | TensorFlow |
    GRU | Streamlit

    **Project:** Real and Fake News Classification

    **Deep Learning Model:** GRU
    """
)
