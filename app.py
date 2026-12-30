
import gradio as gr
import joblib

# Load trained model and vectorizer
model = joblib.load("spam_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

def detect_spam(message):
    if not message.strip():
        return "Please enter a message."

    text = vectorizer.transform([message])
    prediction = model.predict(text)

    if prediction[0] == "spam":
        return "This is a SPAM message!"
    else:
        return "This is NOT a SPAM message!"

app = gr.Interface(
    fn=detect_spam,
    inputs=gr.Textbox(label="Enter your message"),
    outputs=gr.Textbox(label="Prediction"),
    title="AI Spam Message Detector",
    description="Enter a message to check whether it is Spam or Not Spam."
)

if __name__ == "__main__":
    app.launch(server_name="0.0.0.0", server_port=7860)
