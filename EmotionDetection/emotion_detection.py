"""Watson NLP emotion detection client (AI-assisted practice implementation)."""
import requests

URL = (
    "https://sn-watson-emotion.labs.skills.network/v1/"
    "watson.runtime.nlp.v1/NlpService/EmotionPredict"
)
HEADERS = {"grpc-metadata-mm-model-id":
           "emotion_aggregated-workflow_lang_en_stock"}
EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness")


def emotion_detector(text_to_analyze):
    """Return emotion scores and the most strongly detected emotion."""
    if not isinstance(text_to_analyze, str) or not text_to_analyze.strip():
        return dict.fromkeys((*EMOTIONS, "dominant_emotion"))
    response = requests.post(
        URL, headers=HEADERS,
        json={"raw_document": {"text": text_to_analyze}}, timeout=20
    )
    if response.status_code == 400:
        return dict.fromkeys((*EMOTIONS, "dominant_emotion"))
    response.raise_for_status()
    raw = response.json()["emotionPredictions"][0]["emotion"]
    scores = {emotion: raw[emotion] for emotion in EMOTIONS}
    return {**scores, "dominant_emotion": max(scores, key=scores.get)}
