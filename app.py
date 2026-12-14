
import streamlit as st
import pandas as pd
import urllib.request
import zipfile
import io
import os

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score

# Page configuration
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="📩",
    layout="centered"
)

st.title("📩 AI Spam Message Detector")
st.write("Enter a message and let AI predict whether it is Spam or Not Spam.")

# Download and load dataset
@st.cache_resource
def train_model():

    url = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"

    response = urllib.request.urlopen(url)
    with zipfile.ZipFile(io.BytesIO(response.read())) as zip_file:
        with zip_file.open("SMSSpamCollection") as file:
            data = pd.read_csv(
                file,
                sep="\t",
                names=["label", "message"]
            )

    # Convert labels into numbers
    data["label"] = data["label"].map({
        "ham": 0,
        "spam": 1
    })

    X = data["message"]
    y = data["label"]

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Create machine learning pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer()),
        ("classifier", MultinomialNB())
    ])

    # Train model
    model.fit(X_train, y_train)

    # Calculate accuracy
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    return model, accuracy


# Train model
with st.spinner("Training AI model... Please wait"):
    model, accuracy = train_model()

st.success("AI Model is ready!")

st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

# Message input
message = st.text_area(
    "Enter your message here:",
    placeholder="Example: Congratulations! You won a free prize..."
)

# Prediction
if st.button("Check Message"):

    if message.strip():

        prediction = model.predict([message])[0]

        if prediction == 1:
            st.error("🚨 This message is SPAM!")
        else:
            st.success("✅ This message is NOT SPAM!")

    else:
        st.warning("Please enter a message first.")

st.divider()
st.caption("Built using Python, Scikit-learn and Streamlit.")
