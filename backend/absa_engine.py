"""absa_engine.py - negation-aware, confidence-scored aspect-based sentiment engine.

Single source of truth for the API: everything from the research notebook (overall model with
calibrated confidence, negation/contrast aspect engine, implicit aspect detector) lives here.
"""
import json
import logging
import math
import pathlib
import re
import time
import warnings
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional

import joblib
import nltk
import numpy as np
import pandas as pd
from nltk.sentiment.vader import SentimentIntensityAnalyzer
from nltk.tokenize import sent_tokenize
from scipy.optimize import minimize_scalar
from scipy.sparse import csr_matrix, hstack
from scipy.special import softmax
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler

from lexicon import NEGATIVE, POSITIVE, VERY_NEGATIVE, aspect_keywords

SEED = 42
log = logging.getLogger("absa")
# sklearn warns because stop words like "couldnt" normalise to "could not"; harmless here.
warnings.filterwarnings("ignore", message="Your stop_words may be inconsistent")

for _pkg in ("punkt", "punkt_tab", "vader_lexicon", "opinion_lexicon"):
    try:
        nltk.download(_pkg, quiet=True)
    except Exception:                       # offline: data must already be installed
        pass

try:                                        # Hu & Liu (2004) opinion lexicon: ~6.8k product-review opinion words
    from nltk.corpus import opinion_lexicon
    HL_POS = frozenset(opinion_lexicon.positive())
    HL_NEG = frozenset(opinion_lexicon.negative())
except Exception:                           # lexicon unavailable: fall back to VADER only
    HL_POS = HL_NEG = frozenset()

def _build_derived_negatives() -> frozenset:
    """un-/in-/im-/il-/ir- + a positive word -> a negative word we may not have listed."""
    stems = {w for w in HL_POS if len(w) >= 4}
    out = set()
    for w in stems:
        for pre in ("un", "in", "im", "il", "ir"):
            out.add(pre + w)
    return frozenset(out)


# Loaded by load_models(); analyze_review_v2() reads these module globals.
overall_model = None
implicit_detector = None


# ====================================================================================
# Overall model + calibrated confidence
# ====================================================================================
def punctuation_features(texts):
    """Counts of ? ! . , and total punctuation per review (sparse, 5 columns)."""
    rows = []
    for text in texts:
        text = str(text)
        rows.append([text.count("?"), text.count("!"), text.count("."), text.count(","),
                     sum(1 for ch in text if ch in "!?.,;:")])
    return csr_matrix(np.array(rows, dtype=float))


# sklearn's English stop list deletes "not", "no", "never", "nothing", "without"...
# which makes "not good" indistinguishable from "good". Keep the negators.
NEGATORS = frozenset({"not", "no", "never", "nothing", "nobody", "nor",
                      "none", "neither", "without", "cannot"})
STOP_WORDS_KEEP_NEG = sorted(set(ENGLISH_STOP_WORDS) - NEGATORS)


USE_IMPLICIT_NEGATORS = False   # "fails to", "lacks", "w/o", "no longer" behave like explicit negators
USE_ABSENCE_RULE = True         # "no DVD burner" / "without a webcam": a missing feature is negative
USE_DERIVED_NEGATIVES = False   # un-/in-/im-/il-/ir- + positive word: "unreliable", "unresponsive"


def normalize_text(text) -> str:
    """Lowercase and expand negative contractions so negation survives tokenisation
    (can't / cant / doesn't / doesnt / won't -> 'can not' / 'does not' / 'will not')."""
    t = str(text).lower().replace("’", "'")
    t = re.sub(r"-l[rsc]b-", "(", t)
    t = re.sub(r"-r[rsc]b-", ")", t)
    t = re.sub(r"\b(ca|wo|do|does|did|is|was|were|are|has|have|had|could|would|should|must|need|ai)\s+n't\b",
               lambda m: m.group(1) + "n't", t)                 # detached "did n't" -> "didn't"
    if USE_IMPLICIT_NEGATORS:
        t = re.sub(r"\bw/o\b", "without", t)
        t = re.sub(r"\b(?:fail|fails|failed|failing|unable|refuse|refuses|refused|refusing)\s+to\b", "not", t)
        t = re.sub(r"\b(?:lack|lacks|lacked|lacking|absence|missing|devoid)\s+(?:of\s+)?(?=\w)", "without ", t)
        t = re.sub(r"\bfree of\b", "without", t)
        t = re.sub(r"\bno longer\b", "not", t)
    t = re.sub(r"\bwon['’]?t\b", "will not", t)
    t = re.sub(r"\bcan['’]?t\b|\bcannot\b", "can not", t)
    t = re.sub(r"\bain['’]?t\b", "is not", t)
    t = re.sub(r"\b(is|was|are|were|does|did|do|has|have|had|could|would|should)n['’]?t\b",
               r"\1 not", t)
    t = re.sub(r"\b(\w+)n't\b", r"\1 not", t)
    return re.sub(r"\s+", " ", t).strip()


_MARK_CUES = frozenset({"not", "no", "never", "nothing", "nobody", "none", "neither", "nor", "without",
                        "hardly", "barely", "scarcely"})
_MARK_BARRIERS = frozenset({".", ",", ";", ":", "!", "?", "(", ")", "but", "however", "although", "though", "yet"})


def mark_negation(text, span: int = 3) -> str:
    """normalize_text + tag the `span` words after a negation cue: 'not good' -> 'not not_good'.

    Gives a bag-of-words model a distinct feature for negated words (Das & Chen 2001 style).
    """
    out, scope = [], 0
    for tok in re.findall(r"[a-z0-9']+|[.,;:!?()]", normalize_text(text)):
        if tok in _MARK_BARRIERS:
            scope = 0
            if tok.isalnum():
                out.append(tok)
        elif tok in _MARK_CUES:
            scope = span
            out.append(tok)
        elif scope > 0:
            out.append("not_" + tok)
            scope -= 1
        else:
            out.append(tok)
    return " ".join(out)


def expected_calibration_error(probs: np.ndarray, y_idx: np.ndarray, n_bins: int = 15) -> float:
    conf, pred = probs.max(1), probs.argmax(1)
    correct = (pred == y_idx).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece)


@dataclass
class OverallPrediction:
    label: str
    confidence: float          # calibrated top-class probability
    margin: float              # top1 - top2
    entropy: float             # normalised 0..1 (1 = maximally unsure)
    uncertain: bool
    probabilities: Dict[str, float] = field(default_factory=dict)


class OverallSentimentModel:
    """TF-IDF (negators kept) + scaled punctuation features + Logistic Regression,
    with temperature-scaled (calibrated) probabilities used as the confidence meter."""

    def __init__(self, C=1.0, max_iter=2000, calib_frac=0.10, seed=42, uncertain_below=0.60):
        self.vectorizer = TfidfVectorizer(
            preprocessor=mark_negation, stop_words=STOP_WORDS_KEEP_NEG,
            max_features=10000, ngram_range=(1, 2), min_df=2, max_df=0.95, sublinear_tf=True)
        self.scaler = MaxAbsScaler()
        self.clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed)
        self.calib_frac, self.seed, self.uncertain_below = calib_frac, seed, uncertain_below
        self.temperature = 1.0

    def _features(self, texts, fit=False):
        texts = [str(t) for t in texts]
        tf = self.vectorizer.fit_transform(texts) if fit else self.vectorizer.transform(texts)
        punct = punctuation_features(texts)
        punct = self.scaler.fit_transform(punct) if fit else self.scaler.transform(punct)
        return hstack([tf, punct]).tocsr()

    def fit(self, X, y):
        X, y = [str(t) for t in X], np.asarray(y)
        X_fit, X_cal, y_fit, y_cal = train_test_split(
            X, y, test_size=self.calib_frac, random_state=self.seed, stratify=y)
        self.clf.fit(self._features(X_fit, fit=True), y_fit)
        self._fit_temperature(self._features(X_cal), y_cal)
        log.info("Overall model trained | temperature=%.3f", self.temperature)
        return self

    def _logits(self, X) -> np.ndarray:
        z = self.clf.decision_function(X)
        return np.column_stack([-z / 2.0, z / 2.0]) if z.ndim == 1 else z      # binary -> 2 columns

    def _fit_temperature(self, Xc, y_cal):
        logits = self._logits(Xc)
        idx = np.searchsorted(self.clf.classes_, y_cal)
        rows = np.arange(len(idx))

        def nll(T):
            return -np.mean(np.log(softmax(logits / T, axis=1)[rows, idx] + 1e-12))

        self.temperature = float(minimize_scalar(nll, bounds=(0.3, 5.0), method="bounded").x)

    def predict_proba(self, texts, calibrated=True):
        logits = self._logits(self._features(texts))
        return softmax(logits / (self.temperature if calibrated else 1.0), axis=1)

    def predict_one(self, text) -> OverallPrediction:
        p = self.predict_proba([text])[0]
        order = np.argsort(-p)
        ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
        return OverallPrediction(
            label=str(self.clf.classes_[order[0]]), confidence=float(p[order[0]]),
            margin=float(p[order[0]] - p[order[1]]), entropy=ent,
            uncertain=bool(p[order[0]] < self.uncertain_below),
            probabilities={str(c): float(v) for c, v in zip(self.clf.classes_, p)})

    def evaluate(self, X, y):
        y = np.asarray(y)
        y_idx = np.searchsorted(self.clf.classes_, y)
        raw, cal = self.predict_proba(X, calibrated=False), self.predict_proba(X)
        pred = self.clf.classes_[cal.argmax(1)]
        print(f"Accuracy : {accuracy_score(y, pred):.4f}")
        print(f"Macro-F1 : {f1_score(y, pred, average='macro'):.4f}   <- report this, not just accuracy")
        print(classification_report(y, pred, digits=3))
        print(f"ECE before calibration: {expected_calibration_error(raw, y_idx):.4f}")
        print(f"ECE after  calibration: {expected_calibration_error(cal, y_idx):.4f}")
        conf, correct = cal.max(1), (cal.argmax(1) == y_idx)
        print("\nConfidence threshold -> coverage / accuracy of answered reviews")
        for th in (0.50, 0.60, 0.70, 0.80, 0.90):
            m = conf >= th
            if m.any():
                print(f"  >= {th:.2f}: coverage {m.mean():6.1%} | accuracy {correct[m].mean():6.1%}")

    def save(self, path):
        joblib.dump(self, path)

    @staticmethod
    def load(path):
        return joblib.load(path)


# ====================================================================================
# Aspect engine: negation, contrast, intensity
# ====================================================================================
_VADER = SentimentIntensityAnalyzer()
LEXICON = _VADER.lexicon

SCALE = ["very bad", "bad", "avg", "good", "great", "excellent"]      # score 0..5
GENERIC_ASPECTS = {"functionality", "condition"}                        # keywords too generic to split on

NEGATION_CUES = frozenset({"not", "no", "never", "nothing", "nobody", "none", "neither",
                           "nor", "without", "hardly", "barely", "scarcely"})
STRONG_CUES = frozenset({"never", "no", "nothing", "nobody", "none", "without",
                         "hardly", "barely", "scarcely"})
SCOPE_BARRIERS = frozenset({",", ".", ";", ":", "!", "?", "(", ")", "but", "however", "although",
                            "though", "yet", "except", "whereas"})
NEGATION_SCOPE = 4                                                      # tokens after a cue

INTENSIFIERS = frozenset({"very", "really", "extremely", "super", "incredibly",
                          "absolutely", "totally", "so", "too", "highly"})
DOWNTONERS = frozenset({"slightly", "somewhat", "bit", "little", "fairly", "kinda"})
STRONG_POS = frozenset({"excellent", "amazing", "outstanding", "fantastic", "superb", "flawless",
                        "perfect", "awesome", "incredible", "best", "wonderful", "brilliant"})
STRONG_NEG = frozenset({"terrible", "awful", "horrible", "worst", "useless", "garbage", "trash",
                        "junk", "unusable", "pathetic", "disgusting", "horrendous", "abysmal"})
PROBLEM_TERMS = frozenset({
    "lag", "lags", "laggy", "lagging", "drain", "drains", "draining", "freeze", "freezes",
    "freezing", "frozen", "crash", "crashes", "crashed", "crashing", "hang", "hangs", "hanging",
    "slow", "sluggish", "glitch", "glitches", "glitchy", "bug", "bugs", "buggy", "problem",
    "problems", "issue", "issues", "defect", "defective", "faulty", "cracked", "scratched",
    "dead", "died", "dies", "overheat", "overheats", "overheating", "flicker", "flickering",
    "stutter", "stuttering", "reboot", "reboots", "rebooting", "restart", "restarts",
    "restarting", "unresponsive", "broken", "complaint", "complaints"})
EXTRA_NEGATIVE = [
    "doesn't last", "does not last", "doesn't hold a charge", "won't hold a charge",
    "doesn't turn on", "won't turn on", "won't power on", "doesn't power on",
    "stopped charging", "stops charging", "won't charge", "dies quickly", "dies fast"]
EXPECTATION_VERBS = frozenset({
    "work", "works", "worked", "working", "last", "lasts", "lasted", "charge", "charges", "charged",
    "start", "starts", "started", "boot", "boots", "booted", "run", "runs", "ran", "running", "load",
    "loads", "loaded", "connect", "connects", "connected", "respond", "responds", "responded", "turn",
    "turns", "power", "hold", "holds", "held", "function", "functions", "open", "opens", "opened",
    "play", "plays", "played", "read", "reads", "recognize", "recognizes", "recognized", "detect",
    "detects", "detected", "fit", "fits", "stay", "stays", "stayed", "sync", "syncs", "pair", "pairs",
    "install", "installs", "installed", "update", "updates", "updated", "keep", "keeps", "kept",
    "offer", "offers", "provide", "provides", "include", "includes", "allow", "allows"})
DERIVED_NEG: frozenset = frozenset()   # filled after lexicons load (see below)
HL_NOISE = frozenset({"wish", "save", "xp", "important", "hot", "loud"})   # low precision on SemEval-14 Laptops train
_LIKE_OK = frozenset({"i", "we", "not", "really", "also", "do", "did", "would", "will"})


# ---------------- text normalisation + tokenisation ----------------
_IDIOMS = [(r"\bwithout (?:a|any) doubt\b", " "), (r"\bno doubt\b", " "),
           (r"\bnot only\b", "also"), (r"\bnot just\b", "also"),
           (r"\bcan not complain\b", "pleased"), (r"\bno complaints?\b", "pleased"),
           (r"\bnothing to complain\b", "pleased"),
           (r"\bnot to mention\b", "also"), (r"\b(?:could|can) not (?:be|ask for) (?:happier|better|more)\b", "perfect"),
           (r"\bdoes not matter\b", "irrelevant"), (r"\b(?:took|takes) no time(?: at all)?\b", "quick"),
           (r"\bnothing (?:special|fancy|extraordinary)\b", "average"), (r"\bnot (?:great|good) not bad\b", "average")]
_TOK = re.compile(r"[a-z0-9]+|[^\sa-z0-9]")


def normalize_for_rules(text) -> str:
    t = normalize_text(text)                       # from cell 1
    for pat, rep in _IDIOMS:
        t = re.sub(pat, rep, t)
    return t


def tokenize(text: str) -> List[str]:
    return _TOK.findall(text)


class PhraseMatcher:
    """Longest-match-first phrase lookup over a token list."""

    def __init__(self, phrase_scores: Dict[str, float]):
        self._by_first: Dict[str, list] = {}
        for ph, sc in phrase_scores.items():
            toks = tuple(tokenize(normalize_for_rules(ph)))
            if toks:
                self._by_first.setdefault(toks[0], []).append((toks, sc))
        for v in self._by_first.values():
            v.sort(key=lambda x: -len(x[0]))

    def find(self, tokens: List[str]):
        hits, i = [], 0
        while i < len(tokens):
            matched = False
            for toks, sc in self._by_first.get(tokens[i], ()):
                if tuple(tokens[i:i + len(toks)]) == toks:
                    hits.append((i, i + len(toks), sc, " ".join(toks)))
                    i += len(toks)
                    matched = True
                    break
            if not matched:
                i += 1
        return hits


_GOOD_PHRASES = {"very good", "works good", "does work good", "good battery life",
                 "good camera", "good performance", "good condition"}


def build_phrase_matcher() -> PhraseMatcher:
    scores: Dict[str, float] = {}
    for p in POSITIVE:
        scores[p] = 3.0 if (p.startswith("good") or p in _GOOD_PHRASES) else 4.0
    for p in list(NEGATIVE) + EXTRA_NEGATIVE:
        scores[p] = 1.0
    for p in VERY_NEGATIVE:
        scores[p] = 0.0
    return PhraseMatcher(scores)


def build_aspect_regexes():
    per = {a: re.compile(r"\b(?:" + "|".join(re.escape(k) for k in sorted(kws, key=len, reverse=True)) + r")\b", re.I)
           for a, kws in aspect_keywords.items()}
    every = sorted({k for kws in aspect_keywords.values() for k in kws}, key=len, reverse=True)
    return per, re.compile(r"\b(?:" + "|".join(re.escape(k) for k in every) + r")\b", re.I)


PHRASES = build_phrase_matcher()
ASPECT_RES, ALL_KEYWORDS_RE = build_aspect_regexes()


# ---------------- clause scoring ----------------
@dataclass
class Evidence:
    start: int
    end: int
    score: float
    source: str                      # phrase | problem | lexicon
    text: str
    negated: bool = False
    cue: Optional[str] = None
    fixed: bool = False                # already carries its final polarity: never flip it


def extract_evidence(tokens: List[str]) -> List[Evidence]:
    ev, covered = [], set()
    for s, e, sc, txt in PHRASES.find(tokens):
        ev.append(Evidence(s, e, sc, "phrase", txt))
        covered.update(range(s, e))
    for i, tok in enumerate(tokens):
        if i in covered or tok in NEGATION_CUES or tok in INTENSIFIERS or tok in HL_NOISE:
            continue
        if tok in EXPECTATION_VERBS:                        # only meaningful when negated: "did not work"
            if _find_cue(tokens, i) is not None:
                ev.append(Evidence(i, i + 1, 3.0, "expectation", tok))
            continue
        if tok in PROBLEM_TERMS:
            ev.append(Evidence(i, i + 1, 1.0, "problem", tok)); continue
        if tok in STRONG_NEG:
            ev.append(Evidence(i, i + 1, 0.0, "lexicon", tok)); continue
        if tok in STRONG_POS:
            ev.append(Evidence(i, i + 1, 5.0, "lexicon", tok)); continue
        if tok == "like" and (i == 0 or tokens[i - 1] not in _LIKE_OK):
            continue
        v = LEXICON.get(tok)
        if v is None or abs(v) < 1.5:
            if tok in HL_POS and tok not in HL_NOISE:
                ev.append(Evidence(i, i + 1, 3.0, "opinion", tok))
            elif tok in HL_NEG and tok not in HL_NOISE:
                ev.append(Evidence(i, i + 1, 1.0, "opinion", tok))
            elif USE_DERIVED_NEGATIVES and tok in DERIVED_NEG and tok not in HL_POS and v is None:
                ev.append(Evidence(i, i + 1, 1.0, "opinion", tok))
            continue
        if v >= 3.0:
            ev.append(Evidence(i, i + 1, 4.0, "lexicon", tok))
        elif v >= 1.5:
            ev.append(Evidence(i, i + 1, 3.0, "lexicon", tok))
        elif v <= -3.0:
            ev.append(Evidence(i, i + 1, 0.0, "lexicon", tok))
        elif v <= -1.5:
            ev.append(Evidence(i, i + 1, 1.0, "lexicon", tok))
    return sorted(ev, key=lambda x: x.start)


def _find_cue(tokens: List[str], start: int) -> Optional[str]:
    for j in range(start - 1, max(-1, start - 1 - NEGATION_SCOPE), -1):
        if tokens[j] in SCOPE_BARRIERS:
            return None
        if tokens[j] in NEGATION_CUES:
            return tokens[j]
    return None


def _flip(score: float, cue: str) -> float:
    strong = cue in STRONG_CUES
    if score >= 3.0:                       # "not good" -> bad, "not great/perfect" -> avg
        return 1.0 if score <= 3.0 else 1.5
    if score <= 1.0:                       # "not bad" -> good, "never had a problem" -> good
        return 3.0 if strong else 2.5
    return score


def _adjust(tokens, e: Evidence) -> float:
    prev = tokens[e.start - 1] if e.start > 0 else ""
    if e.negated:
        return e.score                     # "not very good" == bad; ignore the intensifier
    if prev in INTENSIFIERS:
        return min(5.0, e.score + 0.5) if e.score >= 3 else max(0.0, e.score - 0.5)
    if prev in DOWNTONERS:
        return e.score + (2.0 - e.score) * 0.4
    return e.score


_BASE_CONF = {"phrase": 0.85, "problem": 0.65, "lexicon": 0.70, "expectation": 0.60, "opinion": 0.60, "absence": 0.65}


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


@dataclass
class ClauseScore:
    score: float
    label: str
    confidence: float
    source: str
    negated: bool
    conflict: bool
    trace: List[str] = field(default_factory=list)
    n_evidence: int = 0
    weight_mass: float = 0.0
    vader_compound: float = 0.0
    n_tokens: int = 0
    feats: Dict[str, float] = field(default_factory=dict)      # evidence summary for the learned polarity head


FALLBACK_SLOPE = 3.0            # VADER compound -> 0-5 score when no rule matched: 2 + slope * compound
DISTANCE_DECAY = 4.0            # evidence this many tokens from the aspect term counts half


def _target_span(tokens: List[str], target: Optional[str]):
    if not target or target == "(implicit)":
        return None
    tt = tokenize(normalize_for_rules(target))
    for i in range(len(tokens) - len(tt) + 1):
        if tokens[i:i + len(tt)] == tt:
            return i, i + len(tt)
    return None


_POSSESSION = frozenset({"have", "has", "had", "include", "includes", "included", "come", "comes", "with"})
_DETERMINERS = frozenset({"a", "an", "the", "any", "much", "many", "more", "some", "its", "my", "your", "their", "built", "in"})


def _absence_evidence(tokens: List[str], span, ev: List[Evidence]) -> Optional[Evidence]:
    """'no DVD burner', 'without a webcam', 'does not have a keypad' -> the aspect is missing -> negative.

    Skipped when the absent thing is a problem ('no lag', 'no wireless issues'): the ordinary flip handles those.
    """
    a, b = span
    for j in range(a - 1, max(-1, a - 5), -1):
        if tokens[j] in SCOPE_BARRIERS:
            return None
        cue = tokens[j]
        if cue in ("no", "without") or (cue == "not" and j + 1 < a and tokens[j + 1] in _POSSESSION):
            between = tokens[j + 1:a]
            if len(between) > 3 or any(t not in _DETERMINERS and t not in _POSSESSION for t in between):
                return None
            if any(t in PROBLEM_TERMS for t in tokens[a:b]):
                return None
            if any(e.source in ("problem", "lexicon", "opinion", "phrase") and b - 1 <= e.start <= b + 2 for e in ev):
                return None                                            # "no wireless issues"
            return Evidence(a, b, 1.0, "absence", f"{cue} {' '.join(tokens[a:b])}", fixed=True)
    return None


def score_clause(clause: str, target: Optional[str] = None) -> ClauseScore:
    tokens = tokenize(normalize_for_rules(clause))
    span = _target_span(tokens, target)
    ev = extract_evidence(tokens)
    if span:                                                      # the aspect term itself is not an opinion
        ev = [e for e in ev if e.source not in ("lexicon", "opinion") or not (e.start < span[1] and e.end > span[0])]
    if USE_ABSENCE_RULE and span:
        absent = _absence_evidence(tokens, span, ev)
        if absent:
            ev.append(absent)
            ev.sort(key=lambda x: x.start)
    if not ev:                                                    # fallback: VADER on the raw clause
        c = _VADER.polarity_scores(clause)["compound"]
        score = min(5.0, max(0.0, 2.0 + FALLBACK_SLOPE * c)) if abs(c) >= 0.05 else 2.0
        return ClauseScore(score, SCALE[min(5, max(0, _round_half_up(score)))], 0.30 + 0.45 * min(1.0, abs(c)), "vader",
                           False, False, [f"no rule matched; VADER compound={c:+.2f}"],
                           n_evidence=0, weight_mass=0.0, vader_compound=c, n_tokens=len(tokens),
                           feats={"has_evidence": 0.0, "rule_score": score, "vader": c, "vader_abs": abs(c),
                                  "log_tokens": math.log1p(len(tokens))})
    trace, final, confs, weights, any_neg = [], [], [], [], False
    fz = defaultdict(float)
    for e in ev:
        orig = e.score
        cue = None if e.fixed else _find_cue(tokens, e.start)
        if e.fixed:
            trace.append(f"'{e.text}' -> missing feature [absence]")
        elif cue:
            e.negated, e.cue = True, cue
            flipped = _flip(e.score, cue)
            trace.append(f"'{cue}' flips '{e.text}' ({SCALE[_round_half_up(e.score)]} -> {SCALE[_round_half_up(flipped)]})")
            e.score, any_neg = flipped, True
        else:
            trace.append(f"'{e.text}' -> {SCALE[_round_half_up(e.score)]} [{e.source}]")
        final.append(_adjust(tokens, e))
        confs.append(_BASE_CONF[e.source])
        if span:
            d = e.start - span[1] + 1 if e.start >= span[1] else span[0] - e.end + 1 if e.end <= span[0] else 0
            weights.append(1.0 / (1.0 + max(0, d) / DISTANCE_DECAY))
        else:
            weights.append(1.0)
        w_ = weights[-1]
        kind = "pos" if orig >= 3.0 else "neg" if orig <= 1.0 else "mid"
        if e.fixed:
            fz["absence"] += 1
        elif kind != "mid":
            tag = "flip_" if e.negated else "plain_"
            fz[tag + kind + "_mass"] += w_ * abs(orig - 2.0)
            fz[tag + kind + "_n"] += 1
            if e.negated:
                fz["strong_cue" if e.cue in STRONG_CUES else "weak_cue"] += 1
        fz["src_" + e.source] += 1
    mean = sum(w * x for w, x in zip(weights, final)) / sum(weights)
    conflict = max(final) >= 3.0 and min(final) <= 1.0
    conf = sum(confs) / len(confs)
    if any_neg:
        conf *= 0.90
    if conflict:
        conf *= 0.60
    idx = min(5, max(0, _round_half_up(mean)))
    src = "phrase" if any(e.source == "phrase" for e in ev) else ev[0].source
    vc = _VADER.polarity_scores(clause)["compound"]
    fz.update({"has_evidence": 1.0, "rule_score": mean, "vader": vc, "vader_abs": abs(vc),
               "log_tokens": math.log1p(len(tokens)), "conflict": float(conflict)})
    return ClauseScore(mean, SCALE[idx], round(conf, 3), src, any_neg, conflict, trace,
                       n_evidence=len(ev), weight_mass=float(sum(weights)),
                       vader_compound=vc, n_tokens=len(tokens), feats=dict(fz))


# ---------------- learned confidence for aspect polarity ----------------
def polarity_of(score: float) -> int:
    """3-way polarity of a 0-5 score: -1 negative, 0 neutral, +1 positive."""
    return 1 if score >= 2.5 else -1 if score <= 1.5 else 0


class ConfidenceCalibrator:
    """P(the polarity we output is right) from rule features, fit on labelled aspect clauses.

    Replaces the hand-set confidence heuristic with a calibrated probability.
    Train it with benchmark.py (SemEval-14) or on your own labelled sheet.
    """
    NAMES = ["src_phrase", "src_lexicon", "src_problem", "src_vader", "negated", "conflict",
             "log_evidence", "strength", "weight_mass", "vader_agrees", "vader_abs", "log_tokens"]

    def __init__(self):
        self.clf = LogisticRegression(C=1.0, max_iter=2000)
        self.fitted = False

    @staticmethod
    def features(cs: "ClauseScore") -> List[float]:
        pol = polarity_of(cs.score)
        vpol = 1 if cs.vader_compound >= 0.05 else -1 if cs.vader_compound <= -0.05 else 0
        return [float(cs.source == "phrase"), float(cs.source in ("lexicon", "opinion", "expectation", "absence")),
                float(cs.source == "problem"), float(cs.source == "vader"), float(cs.negated), float(cs.conflict),
                math.log1p(cs.n_evidence), abs(cs.score - 2.0), cs.weight_mass,
                float(pol == vpol), abs(cs.vader_compound), math.log1p(cs.n_tokens)]

    def fit(self, scores: List["ClauseScore"], correct: List[bool]) -> "ConfidenceCalibrator":
        X = np.array([self.features(c) for c in scores])
        self.clf.fit(X, np.asarray(correct, dtype=int))
        self.fitted = True
        return self

    def predict(self, cs: "ClauseScore") -> float:
        return float(self.clf.predict_proba(np.array([self.features(cs)]))[0, 1])

    def predict_many(self, scores: List["ClauseScore"]) -> np.ndarray:
        return self.clf.predict_proba(np.array([self.features(c) for c in scores]))[:, 1]


aspect_calibrator: Optional[ConfidenceCalibrator] = None     # set by load_models() / train.py


# ---------------- clause splitting + aspect assignment ----------------
_CONTRAST_RE = re.compile(r"\b(?:but|however|although|though|except|whereas|nevertheless)\b|\byet\b", re.I)
_SPLIT_RE = re.compile(r"[,;()]|\band\b|\bplus\b|\bwhile\b|\bbut\b", re.I)


def split_clauses(review) -> List[str]:
    out = []
    for sent in sent_tokenize(str(review)):
        for part in _CONTRAST_RE.split(sent):
            part = part.strip(" ,;:-")
            if part:
                out.append(part)
    return out


def _focus_subclause(text: str, keyword: str) -> str:
    """'Love the phone, battery is bad' -> 'battery is bad': score only the part about this aspect."""
    subs = [s.strip(" ,;:-") for s in _SPLIT_RE.split(text) if s.strip(" ,;:-")]
    if len(subs) < 2:
        return text
    for s in subs:
        if re.search(r"\b" + re.escape(keyword) + r"\b", s, re.I):
            return s if extract_evidence(tokenize(normalize_for_rules(s))) else text
    return text


def explicit_aspect_clauses(review) -> Dict[str, List[dict]]:
    """aspect -> every clause that names it (all mentions, not just the first)."""
    found: Dict[str, List[dict]] = {}
    for clause in split_clauses(review):
        here = [a for a, rx in ASPECT_RES.items() if rx.search(clause)]
        pieces = [(clause, here)]
        if len([a for a in here if a not in GENERIC_ASPECTS]) > 1:     # several aspects in one clause
            pieces = []
            for sub in _SPLIT_RE.split(clause):
                sub = sub.strip(" ,;:-")
                if sub:
                    pieces.append((sub, [a for a, rx in ASPECT_RES.items() if rx.search(sub)]))
        for text, asp in pieces:
            shared = len([a for a in asp if a not in GENERIC_ASPECTS]) > 1
            for a in asp:
                kw = ASPECT_RES[a].search(text).group(0).lower()
                found.setdefault(a, []).append(
                    {"clause": _focus_subclause(text, kw), "keyword": kw,
                     "shared": shared, "implicit": False, "prob": 1.0})
    return found


def confidence_level(c: float) -> str:
    return "High" if c >= 0.75 else "Medium" if c >= 0.50 else "Low"


@dataclass
class AspectResult:
    aspect: str
    label: str
    score: float
    confidence: float
    level: str
    source: str
    negated: bool
    mentions: int
    implicit: bool
    trace: List[str] = field(default_factory=list)


def score_aspect(aspect: str, mentions: List[dict]) -> AspectResult:
    scored = []
    for m in mentions:
        cs = score_clause(m["clause"], m.get("keyword"))
        base = aspect_calibrator.predict(cs) if aspect_calibrator is not None and aspect_calibrator.fitted else cs.confidence
        conf = base * (0.85 if m.get("shared") else 1.0) * m.get("prob", 1.0)
        scored.append((cs, conf, m))
    scores = [cs.score for cs, _, _ in scored]
    mean = sum(scores) / len(scores)
    conf = sum(c for _, c, _ in scored) / len(scored)
    trace = [f"\"{m['clause']}\": " + "; ".join(cs.trace) for cs, _, m in scored]
    if len(scores) > 1 and (max(scores) - min(scores)) >= 2.0:     # mentions disagree
        mean, conf = scores[-1], scored[-1][1] * 0.60              # heuristic: the latest mention wins
        trace.append("mentions disagree -> using the latest one (final state), confidence reduced")
    idx = min(5, max(0, _round_half_up(mean)))
    return AspectResult(aspect, SCALE[idx], round(mean, 2), round(conf, 3), confidence_level(conf),
                        scored[0][0].source, any(cs.negated for cs, _, _ in scored),
                        len(scored), all(m["implicit"] for _, _, m in scored), trace)


# ====================================================================================
# Implicit aspect detection
# ====================================================================================
# Idea: your explicit keyword matches are free labels. Mask every aspect keyword, train a classifier on
# what is LEFT ("___ drains fast"), then use it on clauses that name no aspect ("dies by noon").


def build_masked_dataset(reviews, n_reviews=120_000, max_per_class=30_000, seed=SEED):
    """(masked clause, aspect) pairs from single-aspect clauses of TRAINING reviews only."""
    rng = np.random.RandomState(seed)
    reviews = list(reviews)
    idx = rng.choice(len(reviews), size=min(n_reviews, len(reviews)), replace=False)
    buckets = defaultdict(list)
    for i in idx:
        for clause in split_clauses(reviews[i]):
            hit = [a for a, rx in ASPECT_RES.items() if rx.search(clause)]
            if len(hit) != 1:
                continue
            masked = re.sub(r"\s+", " ", ALL_KEYWORDS_RE.sub(" ", clause)).strip()
            if len(tokenize(masked)) >= 3:
                buckets[hit[0]].append(masked)
    texts, labels = [], []
    for a, items in buckets.items():
        items = list(dict.fromkeys(items))                       # de-duplicate
        if len(items) > max_per_class:
            items = [items[j] for j in rng.choice(len(items), max_per_class, replace=False)]
        texts += items
        labels += [a] * len(items)
    log.info("Masked dataset: %d clauses | %s", len(texts), {a: len(v) for a, v in buckets.items()})
    return texts, labels


class ImplicitAspectDetector:
    def __init__(self, threshold=0.60, min_margin=0.15, seed=SEED):
        self.threshold, self.min_margin, self.seed = threshold, min_margin, seed
        self.pipe = Pipeline([
            ("tfidf", TfidfVectorizer(preprocessor=normalize_text, stop_words=STOP_WORDS_KEEP_NEG,
                                      ngram_range=(1, 2), min_df=5, max_features=60000, sublinear_tf=True)),
            ("clf", LogisticRegression(max_iter=500, C=2.0, class_weight="balanced", random_state=seed))])
        self.fitted = False

    def fit(self, texts, labels):
        counts = Counter(labels)
        keep = {a for a, c in counts.items() if c >= 10}          # stratified split needs >= 2; be safe
        if keep != set(counts):
            log.warning("Dropping aspects with < 10 training clauses: %s", sorted(set(counts) - keep))
            pairs = [(t, l) for t, l in zip(texts, labels) if l in keep]
            texts, labels = [p[0] for p in pairs], [p[1] for p in pairs]
        X_tr, X_va, y_tr, y_va = train_test_split(texts, labels, test_size=0.2, random_state=self.seed, stratify=labels)
        self.pipe.fit(X_tr, y_tr)
        self.fitted = True
        self._report(X_va, y_va)
        return self

    def _report(self, X, y):
        P = self.pipe.predict_proba(X)
        classes = self.pipe.classes_
        pred, conf = classes[P.argmax(1)], P.max(1)
        y = np.asarray(y)
        print("== Mask-and-recover on held-out explicit clauses (proxy metric) ==")
        print(f"Accuracy {accuracy_score(y, pred):.3f} | Macro-F1 {f1_score(y, pred, average='macro'):.3f}")
        print(classification_report(y, pred, digits=3))
        print("Confidence threshold -> coverage / precision")
        for th in (0.40, 0.50, 0.60, 0.70, 0.80, 0.90):
            m = conf >= th
            if m.any():
                print(f"  >= {th:.2f}: coverage {m.mean():6.1%} | precision {(pred[m] == y[m]).mean():6.1%}")

    def detect(self, review) -> List[dict]:
        """Clauses with NO aspect keyword but clear sentiment/problem evidence -> predicted aspect."""
        if not self.fitted:
            return []
        hits = []
        for clause in split_clauses(review):
            toks = tokenize(normalize_for_rules(clause))
            if len(toks) < 3 or ALL_KEYWORDS_RE.search(clause):
                continue
            if not extract_evidence(toks):                        # nothing opinionated -> skip
                continue
            p = self.pipe.predict_proba([clause])[0]
            order = np.argsort(-p)
            top, second = p[order[0]], p[order[1]]
            if top >= self.threshold and (top - second) >= self.min_margin:
                hits.append({"clause": clause, "aspect": str(self.pipe.classes_[order[0]]),
                             "keyword": "(implicit)", "shared": False, "implicit": True, "prob": float(top)})
        return hits


# ====================================================================================
# Analysis API
# ====================================================================================
_POL = {"Positive": 1, "Neutral": 0, "Negative": -1}


def _aspect_pol(score: float) -> int:
    return 1 if score >= 3.0 else -1 if score <= 1.0 else 0


def _bar(c: float, width: int = 10) -> str:
    n = int(round(c * width))
    return "█" * n + "░" * (width - n)


def analyze_review_v2(review, use_implicit=True, verbose=True, overall=None):
    review = str(review).strip()
    overall = overall or overall_model.predict_one(review)
    mentions = explicit_aspect_clauses(review)
    if use_implicit and globals().get("implicit_detector") is not None:
        for hit in implicit_detector.detect(review):
            mentions.setdefault(hit["aspect"], []).append(hit)
    has_contrast = bool(_CONTRAST_RE.search(review))
    results: Dict[str, AspectResult] = {}
    for aspect, ms in mentions.items():
        r = score_aspect(aspect, ms)
        # an aspect that opposes the overall sentiment with no contrast word is suspicious
        if not has_contrast and _aspect_pol(r.score) * _POL.get(overall.label, 0) == -1:
            r.confidence = round(r.confidence * 0.85, 3)
            r.level = confidence_level(r.confidence)
            r.trace.append("disagrees with overall sentiment and no contrast word -> confidence reduced")
        results[aspect] = r

    if verbose:
        flag = "  ⚠ UNCERTAIN" if overall.uncertain else ""
        print(f"Review : {review}")
        print(f"Overall: {overall.label:<8} {_bar(overall.confidence)} {overall.confidence:.0%}{flag}")
        if not results:
            print("Aspects: none detected")
        for a, r in sorted(results.items(), key=lambda kv: -kv[1].confidence):
            tag = " (implicit)" if r.implicit else ""
            neg = " [negation]" if r.negated else ""
            print(f"  {a:<18}{r.label:<10}{_bar(r.confidence)} {r.confidence:.0%} {r.level}{tag}{neg}")
        print()
    return {"overall": asdict(overall), "aspects": {a: asdict(r) for a, r in results.items()}}


# ====================================================================================
# Legacy rules (original notebook) - used only for the old-vs-new comparison
# ====================================================================================
def legacy_find_aspects(review):

    text = str(review).lower()

    found = []

    for aspect, keywords in aspect_keywords.items():

        for keyword in keywords:

            if re.search(
                r"\b" + re.escape(keyword) + r"\b",
                text
            ):

                found.append({
                    "aspect": aspect,
                    "keyword": keyword
                })

                break

    return found

def legacy_get_aspect_context(review, keyword):

    text = str(review)

    sentences = sent_tokenize(text)

    for sentence in sentences:

        if keyword.lower() not in sentence.lower():
            continue

        parts = re.split(
            r"\bbut\b|\bhowever\b|\balthough\b|\bthough\b",
            sentence,
            flags=re.IGNORECASE
        )

        for part in parts:

            if keyword.lower() in part.lower():
                return part.strip()

        return sentence.strip()

    return text


def legacy_aspect_sentiment(context, aspect):

    text = context.lower().strip()

    for phrase in VERY_NEGATIVE:

        if phrase in text:
            return "very bad"

    for phrase in NEGATIVE:

        if phrase in text:
            return "bad"

    for phrase in POSITIVE:

        if phrase in text:
            if (
                phrase.startswith("good")
                or phrase in [
                    "very good",
                    "works good",
                    "does work good",
                    "good battery life",
                    "good camera",
                    "good performance",
                    "good condition"
                ]
            ):
                return "good"

            return "great"
    if re.search(
        r"\b(not|never|no|can't|cannot|couldn't|wouldn't|doesn't|didn't|won't)\b",
        text
    ):

        negative_words = [
            "bad", "good", "great", "work",
            "working", "charge", "charging",
            "change", "use", "functional"
        ]

        for word in negative_words:

            if word in text:
                if (
                    f"not {word}" in text
                    or f"doesn't {word}" in text
                    or f"cannot {word}" in text
                    or f"can't {word}" in text
                    or f"couldn't {word}" in text
                    or f"wouldn't {word}" in text
                ):
                    return "bad"

    # VADER fallback
    score = _VADER.polarity_scores(context)["compound"]


    if score >= 0.70:
        return "excellent"

    elif score >= 0.30:
        return "great"

    elif score >= 0.05:
        return "good"

    elif score > -0.05:
        return "avg"

    elif score > -0.40:
        return "bad"

    else:
        return "very bad"


def legacy_label(review: str, aspect: str) -> Optional[str]:
    """What the ORIGINAL notebook rules would have said for this aspect (None if it never found it)."""
    for item in legacy_find_aspects(review):
        if item["aspect"] == aspect:
            return legacy_aspect_sentiment(legacy_get_aspect_context(review, item["keyword"]), aspect)
    return None


# ====================================================================================
# Explainability: token roles for the UI (negation cue / negated word / positive / negative)
# ====================================================================================
def _find_cue_index(tokens: List[str], start: int) -> Optional[int]:
    for j in range(start - 1, max(-1, start - 1 - NEGATION_SCOPE), -1):
        if tokens[j] in SCOPE_BARRIERS:
            return None
        if tokens[j] in NEGATION_CUES:
            return j
    return None


def explain_review(review: str) -> List[dict]:
    """[{clause, tokens:[{t, role}]}]  role: plain | cue | pos | neg | flip_pos | flip_neg"""
    out = []
    for clause in split_clauses(review):
        tokens = tokenize(normalize_for_rules(clause))
        roles = ["plain"] * len(tokens)
        for e in extract_evidence(tokens):
            cue_idx = _find_cue_index(tokens, e.start)
            kind = "pos" if e.score >= 3.0 else "neg" if e.score <= 1.0 else "plain"
            for k in range(e.start, e.end):
                roles[k] = ("flip_" + kind) if (cue_idx is not None and kind != "plain") else kind
            if cue_idx is not None:
                roles[cue_idx] = "cue"
        out.append({"clause": clause, "tokens": [{"t": t, "r": r} for t, r in zip(tokens, roles)]})
    return out


# ====================================================================================
# Persistence
# ====================================================================================
def save_models(directory) -> None:
    d = pathlib.Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(overall_model, d / "overall_v2.joblib")
    joblib.dump(implicit_detector, d / "implicit_aspect.joblib")
    if aspect_calibrator is not None:
        joblib.dump(aspect_calibrator, d / "aspect_confidence.joblib")
    (d / "config.json").write_text(json.dumps({
        "overall_uncertain_below": overall_model.uncertain_below,
        "implicit_threshold": implicit_detector.threshold,
        "implicit_min_margin": implicit_detector.min_margin,
        "temperature": overall_model.temperature}, indent=2))


def load_models(directory) -> None:
    global overall_model, implicit_detector, aspect_calibrator
    d = pathlib.Path(directory)
    overall_model = joblib.load(d / "overall_v2.joblib")
    implicit_detector = joblib.load(d / "implicit_aspect.joblib")
    cal_path = d / "aspect_confidence.joblib"
    aspect_calibrator = joblib.load(cal_path) if cal_path.exists() else None
    log.info("Models loaded from %s", d)


def models_ready() -> bool:
    return overall_model is not None


# ====================================================================================
# JSON-friendly analysis for the API
# ====================================================================================
def analyze_for_api(review: str, use_implicit: bool = True, compare: bool = False,
                    explain: bool = True) -> dict:
    t0 = time.perf_counter()
    out = analyze_review_v2(review, use_implicit=use_implicit, verbose=False)
    if compare:
        for aspect, r in out["aspects"].items():
            r["legacy_label"] = None if r["implicit"] else legacy_label(review, aspect)
    out["explain"] = explain_review(review) if explain else []
    out["elapsed_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


def overall_predictions(texts: List[str]) -> List[OverallPrediction]:
    """Batch version of overall_model.predict_one (one matrix call instead of one per review)."""
    P = overall_model.predict_proba(texts)
    preds = []
    for p in P:
        order = np.argsort(-p)
        ent = float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p)))
        preds.append(OverallPrediction(
            label=str(overall_model.clf.classes_[order[0]]), confidence=float(p[order[0]]),
            margin=float(p[order[0]] - p[order[1]]), entropy=ent,
            uncertain=bool(p[order[0]] < overall_model.uncertain_below),
            probabilities={str(c): float(v) for c, v in zip(overall_model.clf.classes_, p)}))
    return preds


def detect_columns(df: pd.DataFrame) -> Dict[str, Optional[str]]:
    """Guess which column is which (works for the Amazon Unlocked Mobile layout and similar files)."""
    def find(patterns):
        for c in df.columns:
            lc = str(c).lower().replace("_", " ")
            if any(re.search(p, lc) for p in patterns):
                return c
        return None
    return {
        "text": find([r"^reviews?$", r"review text", r"^text$", r"comment", r"content", r"^body$"]),
        "product": find([r"product", r"^title$", r"^name$", r"asin"]),
        "brand": find([r"brand", r"manufacturer", r"^make$"]),
        "rating": find([r"^rating", r"^stars?$", r"^score$"]),
        "price": find([r"price"]),
        "votes": find([r"vote", r"helpful"]),
    }


def _mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def _rank_groups(groups: dict, min_mentions: int, k: int = 3) -> dict:
    """aspect -> {best:[{name,score,n}], worst:[...]} among groups with enough mentions."""
    out = {}
    aspects = {a for g in groups.values() for a in g["scores"]}
    for a in sorted(aspects):
        rows = [{"name": n, "score": round(float(np.mean(g["scores"][a])), 2), "n": len(g["scores"][a])}
                for n, g in groups.items() if len(g["scores"].get(a, [])) >= min_mentions]
        if rows:
            rows.sort(key=lambda r: -r["score"])
            out[a] = {"best": rows[:k], "worst": list(reversed(rows[-k:])) if len(rows) > k else []}
    return out


def _new_group():
    return {"n": 0, "pos": 0, "rating_sum": 0.0, "rating_n": 0, "price_sum": 0.0, "price_n": 0,
            "scores": defaultdict(list)}


def summarize_dataframe(df: pd.DataFrame, text_col: str, cols: Optional[Dict[str, Optional[str]]] = None,
                        max_rows: int = 3000, use_implicit: bool = True, seed: int = SEED) -> dict:
    """Run the full pipeline on a CSV and return dashboard-ready aggregates that use every useful column
    (product, brand, star rating, price, review votes) when the file has them."""
    t0 = time.perf_counter()
    cols = {**detect_columns(df), **{k: v for k, v in (cols or {}).items() if v}}
    cols["text"] = text_col
    sub = df.dropna(subset=[text_col]).copy()
    total_available = len(sub)
    if len(sub) > max_rows:
        sub = sub.sample(max_rows, random_state=seed)
    reviews = [str(r).strip() for r in sub[text_col]]
    n = len(reviews)

    def col_values(key, numeric=False):
        c = cols.get(key)
        if not c or c not in sub.columns:
            return [None] * n
        if numeric:
            return [None if pd.isna(v) else float(v) for v in pd.to_numeric(sub[c], errors="coerce")]
        return [None if pd.isna(v) else str(v).strip()[:60] for v in sub[c]]

    ratings, prices, votes = col_values("rating", True), col_values("price", True), col_values("votes", True)
    brands, products = col_values("brand"), col_values("product")
    overalls = overall_predictions(reviews)

    overall_counts, uncertain_overall = Counter(), 0
    asp = defaultdict(lambda: {"scores": [], "confs": [], "labels": Counter(), "implicit": 0, "negated": 0,
                               "w_sum": 0.0, "ws_sum": 0.0})
    brand_g, product_g = defaultdict(_new_group), defaultdict(_new_group)
    low_conf, table, conf_all, complaints, mismatches = [], [], [], [], []
    rating_matrix = {str(s): {"Positive": 0, "Neutral": 0, "Negative": 0} for s in range(1, 6)}
    per_review = []                                   # for price bands

    for i, (review, ov) in enumerate(zip(reviews, overalls)):
        out = analyze_review_v2(review, use_implicit=use_implicit, verbose=False, overall=ov)
        overall_counts[ov.label] += 1
        uncertain_overall += int(ov.uncertain)
        v = votes[i] or 0.0
        w = 1.0 + min(v, 100.0)                      # helpfulness weight
        rt = ratings[i]
        if rt is not None and 1 <= round(rt) <= 5:
            rating_matrix[str(int(round(rt)))][ov.label] += 1
            if ((rt >= 4 and ov.label == "Negative") or (rt <= 2 and ov.label == "Positive")) and ov.confidence >= 0.7:
                mismatches.append({"review": review[:240], "rating": rt, "predicted": ov.label,
                                   "confidence": round(ov.confidence, 3), "votes": v})
        for g, key in ((brand_g, brands[i]), (product_g, products[i])):
            if key:
                grp = g[key]
                grp["n"] += 1
                grp["pos"] += int(ov.label == "Positive")
                if rt is not None:
                    grp["rating_sum"] += rt; grp["rating_n"] += 1
                if prices[i]:
                    grp["price_sum"] += prices[i]; grp["price_n"] += 1
        scores_here = []
        for a, r in out["aspects"].items():
            s = asp[a]
            s["scores"].append(r["score"]); s["confs"].append(r["confidence"])
            s["labels"][r["label"]] += 1
            s["implicit"] += int(r["implicit"]); s["negated"] += int(r["negated"])
            s["w_sum"] += w; s["ws_sum"] += w * r["score"]
            conf_all.append(r["confidence"]); scores_here.append(r["score"])
            for g, key in ((brand_g, brands[i]), (product_g, products[i])):
                if key:
                    g[key]["scores"][a].append(r["score"])
            if r["confidence"] < 0.5:
                low_conf.append({"review": review[:220], "aspect": a, "label": r["label"],
                                 "confidence": r["confidence"]})
            if v > 0 and r["label"] in ("very bad", "bad") and r["confidence"] >= 0.5:
                complaints.append({"review": review[:260], "aspect": a, "label": r["label"],
                                   "confidence": r["confidence"], "votes": v})
        per_review.append({"price": prices[i], "pos": ov.label == "Positive", "rating": rt,
                           "score": _mean(scores_here)})
        if len(table) < 300:
            table.append({"review": review[:240], "overall": ov.label,
                          "overall_confidence": round(ov.confidence, 3),
                          "rating": rt, "brand": brands[i], "product": products[i], "votes": votes[i],
                          "aspects": {a: {"label": r["label"], "confidence": r["confidence"],
                                          "implicit": r["implicit"]} for a, r in out["aspects"].items()}})

    aspects = []
    for a, s in asp.items():
        aspects.append({"aspect": a, "mentions": len(s["scores"]),
                        "mean_score": round(float(np.mean(s["scores"])), 3),
                        "weighted_score": round(s["ws_sum"] / s["w_sum"], 3),
                        "mean_confidence": round(float(np.mean(s["confs"])), 3),
                        "implicit": s["implicit"], "negated": s["negated"],
                        "labels": {lab: s["labels"].get(lab, 0) for lab in SCALE}})
    aspects.sort(key=lambda x: -x["mentions"])
    hist = np.histogram(conf_all, bins=10, range=(0, 1))[0].tolist() if conf_all else [0] * 10

    def group_rows(g, limit):
        ranked = sorted(g.items(), key=lambda kv: -kv[1]["n"])[:limit]
        return [{"name": k, "reviews": v["n"], "positive_share": round(v["pos"] / v["n"], 3),
                 "mean_rating": round(v["rating_sum"] / v["rating_n"], 2) if v["rating_n"] else None,
                 "mean_price": round(v["price_sum"] / v["price_n"], 2) if v["price_n"] else None,
                 "scores": {a: round(float(np.mean(x)), 3) for a, x in v["scores"].items() if len(x) >= 2}}
                for k, v in ranked]

    brands_out, products_out = group_rows(brand_g, 10), group_rows(product_g, 10)

    price_bands = []
    pr = pd.DataFrame(per_review)
    pr = pr[pr["price"].notna() & (pr["price"] > 0)] if "price" in pr else pr.iloc[0:0]
    if len(pr) >= 40 and pr["price"].nunique() >= 4:
        pr = pr.assign(band=pd.qcut(pr["price"], 4, duplicates="drop"))
        for band, g in pr.groupby("band", observed=True):
            price_bands.append({"label": f"${band.left:,.0f}–${band.right:,.0f}", "reviews": int(len(g)),
                                "positive_share": round(float(g["pos"].mean()), 3),
                                "mean_rating": round(float(g["rating"].mean()), 2) if g["rating"].notna().any() else None,
                                "mean_aspect_score": round(float(g["score"].mean()), 2) if g["score"].notna().any() else None})

    mismatches.sort(key=lambda m: -m["confidence"])
    n_rated = sum(sum(v.values()) for v in rating_matrix.values())
    complaints.sort(key=lambda c: -c["votes"])
    seen, top_complaints = set(), []
    for c in complaints:
        if c["review"] not in seen:
            seen.add(c["review"]); top_complaints.append(c)
        if len(top_complaints) == 8:
            break
    low_conf.sort(key=lambda x: x["confidence"])

    # ---- plain-language insights ----
    insights = []
    solid = [a for a in aspects if a["mentions"] >= 20]
    if len(solid) >= 2:
        hi, lo = max(solid, key=lambda a: a["mean_score"]), min(solid, key=lambda a: a["mean_score"])
        insights.append(f"Strongest aspect: {hi['aspect'].replace('_', ' ')} (avg {hi['mean_score']:.1f}/5). "
                        f"Weakest: {lo['aspect'].replace('_', ' ')} (avg {lo['mean_score']:.1f}/5).")
    tot_m = sum(a["mentions"] for a in aspects)
    if tot_m:
        neg = sum(a["negated"] for a in aspects)
        insights.append(f"{neg / tot_m:.0%} of aspect mentions involved negation (e.g. “not good”), "
                        "which a plain keyword model would misread.")
        imp = sum(a["implicit"] for a in aspects)
        if imp:
            insights.append(f"{imp:,} mentions were found with no aspect keyword (implicit detection).")
    if n_rated:
        insights.append(f"{len(mismatches)} reviews ({len(mismatches) / n_rated:.1%} of rated ones) have a star rating "
                        "that strongly disagrees with the text, worth a manual look.")
    big = [b for b in brands_out if b["reviews"] >= 20]
    if len(big) >= 2:
        hi, lo = max(big, key=lambda b: b["positive_share"]), min(big, key=lambda b: b["positive_share"])
        insights.append(f"Happiest brand: {hi['name']} ({hi['positive_share']:.0%} positive). "
                        f"Least happy: {lo['name']} ({lo['positive_share']:.0%}).")
    if len(price_bands) >= 2:
        a, b = price_bands[0], price_bands[-1]
        insights.append(f"Positive share is {a['positive_share']:.0%} in the cheapest quartile ({a['label']}) "
                        f"vs {b['positive_share']:.0%} in the priciest ({b['label']}).")
    if top_complaints:
        c = top_complaints[0]
        insights.append(f"Most-voted complaint is about {c['aspect'].replace('_', ' ')} ({int(c['votes'])} votes).")

    return {
        "n_reviews": n, "n_available": total_available,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "detected": {k: v for k, v in cols.items() if v},
        "overall_counts": dict(overall_counts), "uncertain_overall": uncertain_overall,
        "aspects": aspects, "confidence_hist": hist, "low_confidence": low_conf[:25],
        "rating_matrix": rating_matrix if n_rated else {},
        "mismatch": {"count": len(mismatches), "rated": n_rated, "examples": mismatches[:10]},
        "brands": brands_out, "products": products_out,
        "best_worst": {"brand": _rank_groups(brand_g, 8), "product": _rank_groups(product_g, 3)},
        "price_bands": price_bands, "helpful_complaints": top_complaints,
        "insights": insights, "rows": table, "scale": SCALE}


DERIVED_NEG = _build_derived_negatives()
