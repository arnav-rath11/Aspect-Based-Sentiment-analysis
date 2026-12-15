import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import absa_engine as eng  # noqa: E402


def _synthetic_reviews(n=1500, seed=1):
    rnd = random.Random(seed)
    nouns = {"battery": "drains fast", "camera": "takes blurry pictures", "screen": "flickers badly",
             "speaker": "crackles loudly", "processor": "lags and freezes"}
    pos = ["is excellent", "is great", "is really good", "is amazing"]
    neg = ["is terrible", "is bad", "is not good", "is awful"]
    rows = []
    for _ in range(n):
        w = rnd.choice(list(nouns))
        r, day = rnd.random(), rnd.randint(1, 900)
        if r < 0.4:
            rows.append((f"The {w} {rnd.choice(pos)} after {day} days. Love this phone!", "Positive"))
        elif r < 0.8:
            rows.append((f"The {w} {rnd.choice(neg)} and it {nouns[w]} after {day} days. Very disappointed.", "Negative"))
        else:
            rows.append((f"The {w} is okay on day {day}, nothing special. It works.", "Neutral"))
    return rows


@pytest.fixture(scope="session")
def trained_engine():
    rows = _synthetic_reviews()
    texts = [t for t, _ in rows]
    labels = [l for _, l in rows]
    eng.overall_model = eng.OverallSentimentModel().fit(texts, labels)
    m_texts, m_labels = eng.build_masked_dataset(texts, n_reviews=len(texts))
    eng.implicit_detector = eng.ImplicitAspectDetector().fit(m_texts, m_labels)
    return eng
