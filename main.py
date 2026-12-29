"""Tiny sentiment classifier: TF-IDF features and logistic regression.

The training sentences are a hand-written toy set, enough to show the method only.
"""
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

GOOD = ["I love this", "great product and fast delivery", "the movie was wonderful",
        "excellent service", "I am very happy", "amazing quality", "really enjoyed it",
        "fantastic experience", "works perfectly", "highly recommend"]
BAD = ["I hate this", "terrible product and slow delivery", "the movie was awful",
       "poor service", "I am very disappointed", "horrible quality", "really boring",
       "worst experience", "broke immediately", "do not buy"]

model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression())
model.fit(GOOD + BAD, [1] * len(GOOD) + [0] * len(BAD))
for text in sys.argv[1:] or ["wonderful quality, I love it", "awful and boring"]:
    p = model.predict_proba([text])[0, 1]
    print(f"{'positive' if p > 0.5 else 'negative'} ({p:.2f})  {text}")
