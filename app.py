from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

model = joblib.load("model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    result = ""
    user_text = ""
    confidence = ""
    label_class = ""
    summary = ""

    if request.method == "POST":
        user_text = request.form["news"]
        data = vectorizer.transform([user_text])

        prediction = model.predict(data)[0]
        probs = model.predict_proba(data)[0]

        # Adjust this if your label mapping is opposite
        if prediction == 1:
            result = "FAKE NEWS"
            conf = max(probs) * 100
            confidence = f"{conf:.2f}%"
            label_class = "fake"
            summary = "The text matches patterns commonly found in fake news articles."
        else:
            result = "REAL NEWS"
            conf = max(probs) * 100
            confidence = f"{conf:.2f}%"
            label_class = "real"
            summary = "The text matches patterns commonly found in real or misleading news articles."

    return render_template(
        "index.html",
        result=result,
        user_text=user_text,
        confidence=confidence,
        label_class=label_class,
        summary=summary
    )

import os

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)