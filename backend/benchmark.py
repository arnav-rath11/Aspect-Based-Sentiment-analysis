"""Real-data benchmark: SemEval-2014 Task 4 aspect-term polarity (Laptops / Restaurants).

    python benchmark.py --data bench_data        # downloads nothing; expects the .seg files there

Format of the .seg files (ABSA-PyTorch): 3 lines per sample -> sentence with $T$, aspect term, polarity (-1/0/1).
Compares: VADER on the whole sentence, VADER on the aspect's clause, the ORIGINAL notebook rules, and the new engine.
"""
import argparse
import re
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

import absa_engine as eng

NAMES = {-1: "negative", 0: "neutral", 1: "positive"}


def load_seg(path) -> List[dict]:
    lines = [l.rstrip("\n") for l in open(path, encoding="utf-8")]
    out = []
    for i in range(0, len(lines) - 2, 3):
        sent, term, pol = lines[i], lines[i + 1].strip(), lines[i + 2].strip()
        if pol not in {"-1", "0", "1"} or not term:
            continue
        out.append({"sentence": sent.replace("$T$", term), "term": term, "gold": int(pol)})
    return out


def clause_for_term(sentence: str, term: str) -> str:
    """The part of the sentence that talks about this aspect term."""
    rx = re.compile(r"\b" + re.escape(term) + r"\b", re.I)
    for clause in eng.split_clauses(sentence):
        if rx.search(clause):
            return eng._focus_subclause(clause, term.lower())
    return sentence


def polarity_from_score(score: float) -> int:
    return 1 if score >= 2.5 else -1 if score <= 1.5 else 0


def vader_polarity(text: str) -> int:
    c = eng._VADER.polarity_scores(text)["compound"]
    return 1 if c >= 0.05 else -1 if c <= -0.05 else 0


def predict_vader_sentence(ex) -> int:
    return vader_polarity(ex["sentence"])


def predict_vader_clause(ex) -> int:
    return vader_polarity(clause_for_term(ex["sentence"], ex["term"]))


def predict_legacy(ex) -> int:
    ctx = eng.legacy_get_aspect_context(ex["sentence"], ex["term"])
    label = eng.legacy_aspect_sentiment(ctx, "x")
    return {"very bad": -1, "bad": -1, "avg": 0, "good": 1, "great": 1, "excellent": 1}[label]


def predict_engine(ex) -> int:
    cs = eng.score_clause(clause_for_term(ex["sentence"], ex["term"]), ex["term"])
    return polarity_from_score(cs.score)


SYSTEMS: Dict[str, Callable] = {
    "VADER (whole sentence)": predict_vader_sentence,
    "VADER (aspect clause)": predict_vader_clause,
    "Original notebook rules": predict_legacy,
    "New engine": predict_engine,
}


def has_negation(ex) -> bool:
    toks = set(eng.tokenize(eng.normalize_for_rules(clause_for_term(ex["sentence"], ex["term"]))))
    return bool(toks & eng.NEGATION_CUES)


def evaluate(data: List[dict], name: str) -> Dict[str, dict]:
    gold = np.array([d["gold"] for d in data])
    neg_mask = np.array([has_negation(d) for d in data])
    rows = {}
    print(f"\n=== {name}: {len(data)} aspect mentions | {neg_mask.sum()} with negation | "
          f"gold: {{pos {np.mean(gold==1):.0%}, neu {np.mean(gold==0):.0%}, neg {np.mean(gold==-1):.0%}}}")
    print(f"{'system':<26}{'acc':>7}{'macro-F1':>10}{'neg-acc':>10}{'neg-F1':>9}")
    for label, fn in SYSTEMS.items():
        pred = np.array([fn(d) for d in data])
        rows[label] = {
            "acc": accuracy_score(gold, pred), "f1": f1_score(gold, pred, average="macro"),
            "neg_acc": accuracy_score(gold[neg_mask], pred[neg_mask]) if neg_mask.any() else float("nan"),
            "neg_f1": f1_score(gold[neg_mask], pred[neg_mask], average="macro") if neg_mask.any() else float("nan")}
        r = rows[label]
        print(f"{label:<26}{r['acc']:>7.3f}{r['f1']:>10.3f}{r['neg_acc']:>10.3f}{r['neg_f1']:>9.3f}")
    return rows


def clause_scores(data: List[dict]):
    scores = [eng.score_clause(clause_for_term(d["sentence"], d["term"]), d["term"]) for d in data]
    correct = [eng.polarity_of(cs.score) == d["gold"] for cs, d in zip(scores, data)]
    return scores, correct


def ece(conf: np.ndarray, correct: np.ndarray, bins: int = 10) -> float:
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(total)


def fit_confidence_calibrator(train: List[dict]) -> "eng.ConfidenceCalibrator":
    scores, correct = clause_scores(train)
    return eng.ConfidenceCalibrator().fit(scores, correct)


def calibration_report(cal: "eng.ConfidenceCalibrator", data: List[dict], name: str) -> None:
    from sklearn.metrics import brier_score_loss, roc_auc_score
    scores, correct = clause_scores(data)
    y = np.array(correct, dtype=int)
    heur = np.array([cs.confidence for cs in scores])
    learned = cal.predict_many(scores)
    print(f"\n--- Aspect confidence on {name} ({len(data)} mentions, polarity accuracy {y.mean():.3f}) ---")
    print(f"{'confidence':<22}{'ECE':>8}{'Brier':>8}{'AUROC':>8}")
    for label, c in (("hand-set heuristic", heur), ("learned + calibrated", learned)):
        print(f"{label:<22}{ece(c, y):>8.3f}{brier_score_loss(y, c):>8.3f}{roc_auc_score(y, c):>8.3f}")
    order = np.argsort(-learned)
    print("learned confidence -> accuracy of the most-confident X% (abstain on the rest)")
    for frac in (1.0, 0.8, 0.6, 0.4):
        top = order[: int(len(order) * frac)]
        print(f"  top {frac:>4.0%}: accuracy {y[top].mean():.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bench_data")
    args = ap.parse_args()
    d = Path(args.data)
    for split, files in [("Laptops TRAIN (dev)", "Laptops_Train.xml.seg"),
                         ("Laptops TEST (report)", "Laptops_Test_Gold.xml.seg"),
                         ("Restaurants TRAIN (transfer, never tuned)", "Restaurants_Train.xml.seg")]:
        if (d / files).exists():
            evaluate(load_seg(d / files), split)
    if (d / "Laptops_Train.xml.seg").exists() and (d / "Laptops_Test_Gold.xml.seg").exists():
        cal = fit_confidence_calibrator(load_seg(d / "Laptops_Train.xml.seg"))
        calibration_report(cal, load_seg(d / "Laptops_Test_Gold.xml.seg"), "Laptops TEST (calibrator fit on Laptops TRAIN)")
        if (d / "Restaurants_Train.xml.seg").exists():
            calibration_report(cal, load_seg(d / "Restaurants_Train.xml.seg"), "Restaurants (transfer)")


if __name__ == "__main__":
    main()
