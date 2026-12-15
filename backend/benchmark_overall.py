"""Real-text check of the OVERALL model: negators kept vs dropped, and temperature-scaled confidence.

Uses NLTK's sentence_polarity corpus (Pang & Lee, 10,662 movie-review sentences, binary).
Domain differs from phone reviews; it tests the METHOD (negation handling + calibration), not phone accuracy.

    python benchmark_overall.py
"""
import nltk
import numpy as np
from nltk.corpus import sentence_polarity
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

import absa_engine as eng

NEG = __import__("re").compile(r"\b(?:not|no|never|nothing|without|hardly|barely)\b")


class Baseline(eng.OverallSentimentModel):
    """Identical pipeline but with sklearn's stop_words='english' (drops 'not', 'no', 'never'...)."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=10000, ngram_range=(1, 2),
                                          min_df=2, max_df=0.95, sublinear_tf=True)


class Kept(eng.OverallSentimentModel):
    """Negators kept as ordinary words, without scope marking."""
    def __init__(self, **kw):
        super().__init__(**kw)
        self.vectorizer = TfidfVectorizer(preprocessor=eng.normalize_text, stop_words=eng.STOP_WORDS_KEEP_NEG,
                                          max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95,
                                          sublinear_tf=True)


def ece(conf, correct, bins=10):
    edges, total = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return total


def main(seeds=(1, 2, 3)):
    nltk.download("sentence_polarity", quiet=True)
    texts = [" ".join(s) for c in ("pos", "neg") for s in sentence_polarity.sents(categories=c)]
    labels = ["Positive"] * len(sentence_polarity.sents(categories="pos")) + ["Negative"] * len(sentence_polarity.sents(categories="neg"))
    rows = []
    for seed in seeds:
        Xtr, Xte, ytr, yte = train_test_split(texts, labels, test_size=0.2, random_state=seed, stratify=labels)
        yte = np.array(yte)
        mask = np.array([bool(NEG.search(eng.normalize_text(t))) for t in Xte])
        res = {}
        for name, cls in (("negators dropped (baseline)", Baseline), ("negators kept", Kept),
                          ("kept + scope marking (ours)", eng.OverallSentimentModel)):
            m = cls(seed=seed).fit(Xtr, ytr)
            P = m.predict_proba(Xte)
            pred = m.clf.classes_[P.argmax(1)]
            raw = m.predict_proba(Xte, calibrated=False)
            y_idx = np.searchsorted(m.clf.classes_, yte)
            res[name] = (accuracy_score(yte, pred), accuracy_score(yte[mask], pred[mask]),
                         ece(raw.max(1), raw.argmax(1) == y_idx), ece(P.max(1), P.argmax(1) == y_idx), mask.sum())
        rows.append(res)
    print(f"sentence_polarity, {len(texts)} sentences, mean of {len(seeds)} random splits "
          f"({int(np.mean([r[list(r)[0]][4] for r in rows]))} negation sentences per test split)")
    print(f"{'model':<30}{'acc':>7}{'neg-acc':>9}{'ECE raw':>10}{'ECE calib':>11}")
    for name in rows[0]:
        a = np.mean([r[name][0] for r in rows]); n = np.mean([r[name][1] for r in rows])
        e0 = np.mean([r[name][2] for r in rows]); e1 = np.mean([r[name][3] for r in rows])
        print(f"{name:<30}{a:>7.3f}{n:>9.3f}{e0:>10.3f}{e1:>11.3f}")


if __name__ == "__main__":
    main()
