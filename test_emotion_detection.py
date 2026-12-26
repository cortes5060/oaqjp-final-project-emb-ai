# AI-assisted practice code; see README for attribution.
"""Practice tests with deterministic mock responses, plus Flask routes."""
import unittest
from unittest.mock import Mock, patch
from EmotionDetection import emotion_detector
from server import app


class EmotionTests(unittest.TestCase):
    """Check score transformations, invalid text, and HTTP handling."""

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_scores(self, post):
        response = Mock(status_code=200)
        response.json.return_value = {"emotionPredictions": [
            {"emotion": {"anger": 0.1, "disgust": 0.01, "fear": 0.02,
                         "joy": 0.9, "sadness": 0.05}}]}
        post.return_value = response
        result = emotion_detector("The delivery was great!")
        self.assertEqual(result["dominant_emotion"], "joy")
        self.assertEqual(result["joy"], 0.9)

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_blank(self, post):
        self.assertIsNone(emotion_detector("  ")["dominant_emotion"])
        post.assert_not_called()

    @patch("EmotionDetection.emotion_detection.requests.post")
    def test_bad_request(self, post):
        post.return_value = Mock(status_code=400)
        self.assertTrue(all(v is None for v in emotion_detector("x").values()))

    def test_home(self):
        self.assertEqual(app.test_client().get("/").status_code, 200)

    def test_blank_route(self):
        response = app.test_client().get("/emotionDetector?textToAnalyze=")
        self.assertIn(b"Invalid text!", response.data)


if __name__ == "__main__":
    unittest.main()
