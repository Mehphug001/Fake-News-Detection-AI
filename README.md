@'
# 📰 Fake News Detection System

An AI-powered Fake News Detection System built using Machine Learning and Natural Language Processing (NLP). The application analyzes news article text and predicts whether the news is **Real** or **Fake**.

## 🚀 Features

- Real-time fake and real news classification
- Machine Learning-based text analysis
- TF-IDF feature extraction
- Prediction confidence visualization
- Explainable predictions using feature contributions
- Interactive Streamlit dashboard
- Prediction history
- Model performance visualization

## 🛠️ Technologies Used

- Python
- Machine Learning
- Natural Language Processing (NLP)
- Scikit-learn
- TF-IDF Vectorizer
- Passive Aggressive Classifier
- Pandas
- NumPy
- Matplotlib
- Streamlit
- Joblib

## 📂 Project Structure

```text
Fake-News-Detection/
│
├── app.py
├── train.py
├── test_model.py
├── prepare_data.py
├── check_dataset.py
├── eda.py
├── inspect_errors.py
├── tune_threshold.py
├── text_utils.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── best_model.pkl
│
├── results/
│
└── notebooks/