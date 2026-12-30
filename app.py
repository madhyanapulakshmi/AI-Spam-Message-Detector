
import streamlit as st
import joblib

model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

st.title("AI Spam Message Detector")
st.write("Check whether your message is Spam or Not Spam.")

message = st.text_area("Enter your message:")

if st.button("Check Message"):
    if message.strip():
        text = vectorizer.transform([message])
        prediction = model.predict(text)

        if prediction[0] == "spam":
            st.error("This is a SPAM message!")
        else:
            st.success("This is NOT a SPAM message!")
    else:
        st.warning("Please enter a message.")
