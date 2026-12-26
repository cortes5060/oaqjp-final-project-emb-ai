# AI-assisted practice code; see README for attribution.
"""Flask interface for the Watson NLP emotion detector."""
from flask import Flask, render_template, request
from requests import RequestException
from EmotionDetection import emotion_detector

app = Flask(__name__)


@app.route("/")
def index():
    """Render the starter application interface."""
    return render_template("index.html")


@app.route("/emotionDetector")
def detect():
    """Analyze text submitted through the user interface."""
    text = request.args.get("textToAnalyze", "")
    try:
        result = emotion_detector(text)
    except (RequestException, KeyError, IndexError, ValueError):
        return "Emotion service unavailable. Please try again.", 503
    dominant = result["dominant_emotion"]
    if dominant is None:
        return "Invalid text! Please try again!"
    scores = ", ".join(
        f"'{emotion}': {score}" for emotion, score in result.items()
        if emotion != "dominant_emotion"
    )
    return (
        f"For the given statement, the system response is {scores}. "
        f"The dominant emotion is <strong>{dominant}</strong>."
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
