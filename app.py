
import streamlit as st
import pandas as pd
import joblib
import json
import os
import matplotlib.pyplot as plt


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =========================================================
# CUSTOM CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #ffffff;
}

[data-testid="stSidebar"] {
    background-color: #111c32;
}

h1, h2, h3 {
    color: #60a5fa;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border-radius: 8px;
    border: none;
    padding: 10px 20px;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

div[data-testid="stMetric"] {
    background-color: #172554;
    padding: 15px;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# LOAD TRAINED MODEL
# =========================================================

@st.cache_resource
def load_model():

    model_path = "models/best_model.pkl"

    if not os.path.exists(model_path):
        return None

    return joblib.load(model_path)


model = load_model()


# =========================================================
# CHECK MODEL
# =========================================================

if model is None:

    st.error(
        "Trained model not found. "
        "Please run python train.py first."
    )

    st.stop()


# =========================================================
# EXPLAINABLE AI FUNCTION
# =========================================================

def explain_prediction(model, news_text, top_n=8):

    vectorizer = model.named_steps["tfidf"]
    classifier = model.named_steps["classifier"]

    # Convert text into TF-IDF features
    tfidf_matrix = vectorizer.transform([news_text])

    # Get feature names and classifier coefficients
    feature_names = vectorizer.get_feature_names_out()
    coefficients = classifier.coef_[0]

    # Calculate feature contributions
    contributions = (
        tfidf_matrix.multiply(coefficients).toarray()[0]
    )

    # Features supporting FAKE NEWS
    fake_indices = contributions.argsort()[::-1]

    fake_terms = [
        (feature_names[i], contributions[i])
        for i in fake_indices
        if contributions[i] > 0
    ][:top_n]

    # Features supporting REAL NEWS
    real_indices = contributions.argsort()

    real_terms = [
        (feature_names[i], contributions[i])
        for i in real_indices
        if contributions[i] < 0
    ][:top_n]

    return fake_terms, real_terms


# =========================================================
# PREDICTION FUNCTION
# =========================================================

def predict_news(news_text):

    prediction = int(model.predict([news_text])[0])

    decision_score = float(
        model.decision_function([news_text])[0]
    )

    if prediction == 1:
        result = "FAKE NEWS"
    else:
        result = "REAL NEWS"

    return result, decision_score


# =========================================================
# SIDEBAR NAVIGATION
# =========================================================

st.sidebar.title("📰 Fake News Detector")

st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "News Detection",
        "Model Performance",
        "Prediction History"
    ]
)

st.sidebar.markdown("---")

st.sidebar.info(
    "Machine Learning + NLP + TF-IDF + Explainable AI"
)


# =========================================================
# HOME PAGE
# =========================================================

if page == "Home":

    st.title("📰 Fake News Detection System")

    st.markdown(
        "### AI-Based Fake News Detection and Explainable News Analysis"
    )

    st.write(
        """
        This application uses Natural Language Processing and
        Machine Learning to classify news articles as REAL or FAKE.

        It also provides an explanation of the words and phrases
        that influenced the model's prediction.
        """
    )

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("🔍 News Classification")

        st.write(
            """
            - Enter a news headline.
            - Enter the complete news article.
            - Get a REAL or FAKE prediction.
            - View the model's decision score.
            """
        )

    with col2:

        st.subheader("🧠 Explainable AI")

        st.write(
            """
            - Examine influential words and phrases.
            - See terms supporting the FAKE classification.
            - See terms supporting the REAL classification.
            - Understand the model's decision direction.
            """
        )

    st.markdown("---")

    st.subheader("Project Technologies")

    tech1, tech2, tech3, tech4 = st.columns(4)

    tech1.metric("Language", "Python")
    tech2.metric("NLP", "TF-IDF")
    tech3.metric("Algorithm", "Machine Learning")
    tech4.metric("Interface", "Streamlit")

    st.markdown("---")

    st.caption(
        "Note: This system identifies patterns learned from its "
        "training dataset. It does not independently verify news facts."
    )


# =========================================================
# NEWS DETECTION PAGE
# =========================================================

elif page == "News Detection":

    st.title("🔍 Fake News Detection")

    st.write(
        "Enter a headline and full news article to analyse."
    )

    headline = st.text_input(
        "News Headline",
        placeholder="Enter news headline here..."
    )

    news_article = st.text_area(
        "News Article",
        height=250,
        placeholder="Paste the complete news article here..."
    )

    if st.button("Analyse News", use_container_width=True):

        if not headline.strip():

            st.warning("Please enter a news headline.")

        elif not news_article.strip():

            st.warning("Please enter the news article.")

        else:

            combined_text = (
                headline.strip() + " " + news_article.strip()
            )

            result, score = predict_news(combined_text)

            # Save prediction in session history
            if "history" not in st.session_state:
                st.session_state.history = []

            st.session_state.history.append({
                "Headline": headline,
                "Prediction": result,
                "Decision Score": round(score, 4)
            })

            st.markdown("---")

            st.subheader("Prediction Result")

            if result == "FAKE NEWS":

                st.error("🚨 FAKE NEWS DETECTED")

            else:

                st.success("✅ REAL NEWS PREDICTED")

            col1, col2 = st.columns(2)

            with col1:

                st.metric(
                    "Prediction",
                    result
                )

            with col2:

                st.metric(
                    "Decision Score",
                    f"{score:.4f}"
                )

            st.caption(
                "For this classifier, a positive decision score "
                "supports FAKE NEWS; a negative score supports "
                "REAL NEWS. The score is not a probability."
            )

            # =================================================
            # EXPLAINABLE AI
            # =================================================

            st.markdown("---")

            st.subheader("🧠 Explainable AI Analysis")

            st.write(
                """
                The following terms contributed to the direction
                of the model's classification. They are model
                feature contributions, not proof of factual accuracy.
                """
            )

            fake_terms, real_terms = explain_prediction(
                model,
                combined_text
            )

            col1, col2 = st.columns(2)

            with col1:

                st.markdown("### 🔴 Supporting FAKE")

                if fake_terms:

                    fake_df = pd.DataFrame(
                        fake_terms,
                        columns=["Word / Phrase", "Contribution"]
                    )

                    st.dataframe(
                        fake_df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.info(
                        "No positive feature contributions found."
                    )

            with col2:

                st.markdown("### 🟢 Supporting REAL")

                if real_terms:

                    real_df = pd.DataFrame(
                        real_terms,
                        columns=["Word / Phrase", "Contribution"]
                    )

                    st.dataframe(
                        real_df,
                        use_container_width=True,
                        hide_index=True
                    )

                else:

                    st.info(
                        "No negative feature contributions found."
                    )


# =========================================================
# MODEL PERFORMANCE PAGE
# =========================================================

elif page == "Model Performance":

    st.title("📊 Model Performance")

    metrics_path = "results/final_metrics.json"
    comparison_path = "results/model_comparison.csv"

    # Display final test metrics
    if os.path.exists(metrics_path):

        with open(metrics_path, "r") as file:

            metrics = json.load(file)

        st.subheader("Best Model")

        st.info(metrics["best_model"])

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Test Accuracy",
                f'{metrics["test_accuracy"] * 100:.2f}%'
            )

            st.metric(
                "Test Precision",
                f'{metrics["test_precision"] * 100:.2f}%'
            )

        with col2:

            st.metric(
                "Test Recall",
                f'{metrics["test_recall"] * 100:.2f}%'
            )

            st.metric(
                "Test F1 Score",
                f'{metrics["test_f1_score"] * 100:.2f}%'
            )

    else:

        st.warning("Final metrics file not found.")

    st.markdown("---")

    # =====================================================
    # MODEL COMPARISON
    # =====================================================

    st.subheader("Model Comparison")

    if os.path.exists(comparison_path):

        comparison_df = pd.read_csv(comparison_path)

        st.dataframe(
            comparison_df,
            use_container_width=True,
            hide_index=True
        )

        # Prepare chart data
        chart_df = comparison_df.set_index("Model")[
            ["Accuracy", "Precision", "Recall", "F1 Score"]
        ]

        # Create grouped bar chart
        fig, ax = plt.subplots(figsize=(10, 5))

        chart_df.plot(
            kind="bar",
            ax=ax,
            width=0.75
        )

        ax.set_title(
            "Machine Learning Model Comparison",
            fontsize=14
        )

        ax.set_xlabel("Models")
        ax.set_ylabel("Performance Score")
        ax.set_ylim(0, 1.05)

        ax.legend(
            title="Evaluation Metrics",
            loc="lower right"
        )

        plt.xticks(
            rotation=15,
            ha="right"
        )

        plt.tight_layout()

        st.pyplot(fig)

        plt.close(fig)

    else:

        st.warning("Model comparison file not found.")


# =========================================================
# PREDICTION HISTORY PAGE
# =========================================================

elif page == "Prediction History":

    st.title("📜 Prediction History")

    if (
        "history" in st.session_state
        and len(st.session_state.history) > 0
    ):

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True,
            hide_index=True
        )

        # Download prediction history
        csv_data = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="⬇️ Download Prediction History",
            data=csv_data,
            file_name="prediction_history.csv",
            mime="text/csv"
        )

        # Clear prediction history
        if st.button("Clear History"):

            st.session_state.history = []

            st.rerun()

    else:

        st.info(
            "No prediction history available. "
            "Analyse some news articles first."
        )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "Fake News Detection System | Python | Machine Learning | NLP | Streamlit"
)
