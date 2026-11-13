# 📰 Fake News Detection Using NLP and Deep Learning

## 📌 Project Overview

Fake News Detection is an NLP and Deep Learning project that classifies news articles as **Fake News** or **Real News**.

This project uses different word embedding techniques and deep learning models to understand textual information and identify potentially misleading news articles.

## 🌐 Live Demo

🚀 **Try the deployed application here:**

[Fake News Detection – Streamlit App](https://fake-news-detection-123.streamlit.app/)

Enter a news headline and news article to predict whether the news is Fake or Real.

## 🎯 Project Objectives

- Detect fake and real news articles.
- Perform text preprocessing using NLP techniques.
- Convert text into numerical representations using word embeddings.
- Train and compare different deep learning models.
- Evaluate model performance.
- Deploy the best-performing model using Streamlit.

## 🛠️ Technologies Used

- Python
- Natural Language Processing (NLP)
- NumPy
- Pandas
- NLTK
- Scikit-learn
- TensorFlow / Keras
- Streamlit
- Gensim

## 📚 Models Implemented

The following approaches were implemented and evaluated:

1. **Word2Vec – CBOW**
2. **Word2Vec – Skip-gram**
3. **GloVe**
4. **FastText**
5. **Simple Recurrent Neural Network (RNN)**

## 🏆 Best Performing Model

**Simple RNN (Recurrent Neural Network)**

The Simple RNN model was selected for deployment based on the performance evaluation conducted during experimentation.

The trained RNN model is used in the Streamlit application to classify news articles.

## 🔄 Project Workflow

1. Dataset collection
2. Data cleaning and preprocessing
3. Text tokenization
4. Stopword removal
5. Lemmatization
6. Word embedding generation
7. Model training
8. Model evaluation and comparison
9. Saving the trained RNN model and tokenizer
10. Streamlit application development
11. Application deployment

## 📂 Project Structure

```text
Fake-News-Detection/
│
├── app.py
├── RNN_model.keras
├── tokenizer.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## 📦 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Nagaraju681/Fake-News-Detection.git
```

### 2. Navigate to the Project Folder

```bash
cd Fake-News-Detection
```

### 3. Install Required Libraries

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

## 💻 Application Features

- Enter a news headline.
- Enter a news article.
- Predict whether the news is Fake or Real.
- Get predictions using the trained Simple RNN model.
- User-friendly Streamlit interface.

## 📁 Saved Model Files

| File Name | Description |
|---|---|
| `RNN_model.keras` | Trained Simple RNN model |
| `tokenizer.pkl` | Saved text tokenizer |
| `app.py` | Streamlit application |
| `requirements.txt` | Required Python libraries |
| `README.md` | Project documentation |

## 🌍 Deployment

The application is deployed using **Streamlit Community Cloud**.

- **GitHub Repository:** [Fake News Detection](https://github.com/Nagaraju681/Fake-News-Detection)
- **Live Application:** [Open Streamlit App](https://fake-news-detection-123.streamlit.app/)

## 👨‍💻 Author

**Simma Nagaraju**

B.Tech – Computer Science and Engineering (2026)

GitHub: [Nagaraju681](https://github.com/Nagaraju681)

---

⭐ If you find this project useful, please consider giving it a star on GitHub!
