<div align="center">

<img src="frontend/public/icons/icon-192.png" width="110" alt="ABSA Studio logo" />

# 🔬 ABSA Studio

### *Don't just ask "is this review good or bad?" — ask **"what exactly did they love, and what exactly broke?"***

**Aspect-Based Sentiment Analysis · negation-aware · calibrated confidence · installable PWA**

<p>
  <img src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white" />
  <img src="https://img.shields.io/badge/Next.js-16-000000?style=for-the-badge&logo=nextdotjs&logoColor=white" />
  <img src="https://img.shields.io/badge/React-19-61DAFB?style=for-the-badge&logo=react&logoColor=black" />
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" />
  <img src="https://img.shields.io/badge/Tailwind-3-06B6D4?style=for-the-badge&logo=tailwindcss&logoColor=white" />
  <img src="https://img.shields.io/badge/Docker-ready-2496ED?style=for-the-badge&logo=docker&logoColor=white" />
  <img src="https://img.shields.io/badge/PWA-installable-5A0FC8?style=for-the-badge&logo=pwa&logoColor=white" />
</p>

[✨ Why](#-why-this-exists) · [🎬 Features](#-features) · [🧠 The Algorithm](#-the-algorithm-how-it-thinks) · [📊 Benchmarks](#-benchmarks-honest-numbers) · [🚀 Quick Start](#-quick-start) · [🌐 Deploy](#-deploy) · [👥 Contributors](#-contributors)

</div>

---

## ✨ Why this exists

A phone review says:

> *"Love the display, but the battery doesn't last and the camera is not good."*

A normal sentiment model says **"Mixed. 52% positive."** Useless.

**ABSA Studio** says:

| Aspect | Verdict | Why |
|---|---|---|
| 📺 display | 🟢 **great** | `love` → positive |
| 🔋 battery | 🔴 **bad** | `doesn't last` → negated expectation verb |
| 📷 camera | 🔴 **bad** | `not` flips `good` → bad |

Every verdict comes with a **confidence score** and a **trace** showing exactly which words triggered it, so you never have to trust a black box.

> Built for product teams, researchers and curious students who have **thousands of reviews and no time to read them.**

---

## 🎬 Features

| | |
|---|---|
| ⚡ **Live Analyzer** | Paste one review, get overall sentiment plus a per-aspect breakdown, gauges, confidence bars and a token-level "how the engine read it" view. |
| 📂 **Dataset Dashboard** | Upload a CSV and get charts, heatmaps, best/worst products per aspect, brand scorecards, star-rating vs text mismatches, price-quartile views and helpfulness-weighted complaints. |
| 🔍 **Explainable by design** | Every aspect carries a human-readable trace: `'not' flips 'good' (good -> bad)`. |
| 🎯 **Honest confidence** | Calibrated probabilities, not made-up percentages. The model can say *"I'm not sure"*. |
| 🙅 **Negation-aware** | `not good`, `never had a problem`, `no DVD burner`, `didn't work`: handled by dedicated rules. |
| 👻 **Implicit aspects** | `"dies by noon"` is detected as a **battery** comment even though the word *battery* never appears. |
| 📱 **Installable PWA** | Add it to your phone's home screen. The app shell and your **history work offline**. |
| 🐳 **One-command run** | `docker compose up` and you are live. |

**11 aspects tracked:** `battery` · `camera` · `display` · `performance` · `audio` · `buttons` · `charging_port` · `build_quality` · `functionality` · `condition` · `language_settings`

---

## 🧠 The Algorithm: how it thinks

ABSA Studio runs **two models side by side**, then reconciles them.

```mermaid
flowchart LR
    R([📝 Review]) --> A
    R --> B

    subgraph A [Model 1: Overall sentiment]
      direction TB
      A1[Normalise + mark negation scope] --> A2[TF-IDF 1-2 grams + punctuation features]
      A2 --> A3[Logistic Regression]
      A3 --> A4[Temperature scaling]
    end

    subgraph B [Model 2: Aspect engine]
      direction TB
      B1[Split into clauses] --> B2[Find aspect keywords]
      B2 --> B3[Collect sentiment evidence]
      B3 --> B4[Negation, intensity, distance weighting]
      B4 --> B5[Learned confidence]
      B6[Implicit aspect detector] --> B3
    end

    A4 --> M{{Reconcile}}
    B5 --> M
    M --> O([📊 Overall + per-aspect scores + trace])
```

### Model 1: Overall sentiment (the big picture)

A classic, fast, strong baseline with three clever tweaks:

1. **Keep the negators.** scikit-learn's stop-word list deletes `not`, `no`, `never`, which makes *"not good"* identical to *"good"*. We keep them.
2. **Negation scope marking.** The 3 words after a negation cue get tagged, so `not good at all` becomes `not not_good not_at not_all`. The model now sees *negated good* as its own feature (Das & Chen style). The scope stops at punctuation or words like `but` / `however`.
3. **Temperature scaling.** Raw logistic regression is overconfident. We hold out 10% of the data, fit a single temperature `T` that minimises log loss, and divide the logits by it. Calibration error drops from **0.103 to 0.017 ECE**.

Features are TF-IDF (1-2 grams, 10k features, sublinear TF) plus scaled punctuation counts (`! ? . ,`). The output includes `confidence`, `margin`, normalised `entropy` and an `uncertain` flag when confidence is below 60%.

### Model 2: The aspect engine (the interesting part)

For each review it runs this pipeline:

**① Normalise.** Lowercase, expand contractions (`can't` → `can not`, `doesn't` → `does not`), and rewrite idioms so they do not trigger false negations (`no doubt` is not negative, `no complaints` means pleased).

**② Split into clauses** on sentence boundaries and contrast words (`but`, `however`, `although`, `though`, `yet`, `except`...). *"Great screen but terrible battery"* becomes two independent clauses.

**③ Find aspects** with the keyword lexicon in `lexicon.py`. If one clause names several aspects, it is split further so each aspect is scored on **its own sub-clause only**.

**④ Collect evidence.** Every opinion word becomes a piece of evidence on a **0-5 scale** (`very bad · bad · avg · good · great · excellent`). Sources, in priority order:

| Source | Example | Base confidence |
|---|---|---|
| Phrase lexicon (longest match wins) | `good battery life`, `stopped charging` | 0.85 |
| Strong lexicon words | `terrible`, `flawless` | 0.70 |
| Problem terms | `lag`, `overheats`, `cracked` | 0.65 |
| Hu & Liu opinion lexicon (6.8k words) + VADER | `sturdy`, `flimsy` | 0.60 |
| Expectation verbs | `work`, `last`, `charge` (only count when negated) | 0.60 |
| Missing-feature rule | `no webcam`, `without a keypad` | 0.65 |

**⑤ Apply negation.** Look back up to **4 tokens** for a cue (`not, no, never, without, hardly, barely...`) without crossing a scope barrier (comma, period, `but`...). Then flip:

```text
not good        → bad          (positive evidence flips down)
not bad         → good         (negative evidence flips up)
never had a problem → good     (strong cues flip harder)
did not work    → bad          (expectation verb under negation)
no DVD burner   → missing feature = negative
no wireless issues → good      (absence of a *problem* is positive, so the absence rule backs off)
```

**⑥ Adjust for intensity.** `very / extremely / incredibly` push the score by ±0.5, `slightly / somewhat` pull it toward neutral. Intensifiers are ignored under negation, so *"not very good"* is simply bad.

**⑦ Weight by distance.** Evidence far from the aspect term matters less: `weight = 1 / (1 + distance / 4)`. Words 4 tokens away count half. The clause score is the weighted mean.

**⑧ Merge mentions.** If an aspect is mentioned several times, average the scores. If the mentions **disagree by 2 or more points**, the **latest mention wins** (*"battery was great... then it died"* ends on bad) and confidence is cut by 40%.

**⑨ Fallback.** If no rule matched, fall back to VADER on the raw clause so nothing is silently dropped, with low confidence.

**⑩ Learned confidence.** A logistic regression looks at 12 features of how the score was reached (source type, negated?, conflicting evidence?, evidence count, VADER agreement, clause length...) and outputs **P(this polarity is correct)**. It is trained on **SemEval-2014 Laptops** human labels, so a "90%" actually means roughly 90%.

**⑪ Sanity check.** If an aspect contradicts the overall sentiment and the review has no contrast word, confidence is multiplied by 0.85. Suspicious, but not discarded.

### 👻 Implicit aspect detection: mask and recover

*"Dies by noon every day."* There is no keyword, yet any human knows it is about the battery.

The trick (self-supervised, no manual labelling):

```text
1. Take clauses that mention exactly ONE aspect:   "battery drains fast"
2. MASK every aspect keyword:                      "_____ drains fast"
3. Train a classifier to recover the aspect from what is LEFT.
4. At inference, run it on opinionated clauses that mention NO aspect keyword.
5. Accept only if top probability ≥ 0.60 AND lead over runner-up ≥ 0.15.
```

Your keyword matches become free training labels, so the model learns the *vocabulary around* each aspect (`drains`, `dies`, `lasts`, `fast`, `noon`).

---

## 📊 Benchmarks (honest numbers)

All numbers are on **real, human-labelled data** and reproducible (see [`backend/BENCHMARKS.md`](backend/BENCHMARKS.md)). None of it is phone-review data, so read these as proof that the *methods* work, not as the accuracy you will see on phones.

**Aspect polarity, SemEval-2014 Task 4**

| Split | VADER (whole sentence) | Original notebook rules | **ABSA Studio engine** |
|---|---|---|---|
| Laptops TEST (638) | 0.621 acc | 0.629 acc | **0.702 acc · 0.653 macro-F1** |
| Restaurants (3,608, never tuned on) | 0.651 acc | 0.656 acc | **0.680 acc · 0.585 macro-F1** |

The accuracy gain over the original rules is statistically solid: **+7.4 points on Laptops (95% CI +4.5 to +10.2)**.

**Confidence is trustworthy and lets the system abstain**

| Laptops TEST | Accuracy |
|---|---|
| Answer everything | 0.702 |
| Only the 60% most confident | **0.853** |
| Only the 40% most confident | **0.918** |

Learned confidence also beats the hand-set heuristic: ECE **0.141 → 0.090** on Laptops and **0.098 → 0.044** on Restaurants.

**Negation ablation:** switching negation handling on improves accuracy on negation clauses by **+13.0 points (95% CI +10.0 to +15.9)**.

**Overall model (10,662 sentences, 3 splits):** 0.761 accuracy, **0.741 on negation sentences**, calibration error 0.103 → **0.017**.

> 🧪 **What we are upfront about:** this is a lightweight, interpretable system, not a state-of-the-art one (supervised neural models reach about 0.75-0.80 on Laptops). The gain on negation clauses *within the aspect benchmark* is not statistically proven (the intervals include zero), and we list ideas that were tried and did **not** help in the benchmark file. Science over hype.

---

## 🏗️ Project structure

```text
absa-app/
├── backend/                     🐍 FastAPI + the ML engine
│   ├── absa_engine.py           🧠 the whole algorithm (overall model, aspect engine, implicit detector)
│   ├── lexicon.py               📚 aspect keywords + phrase lexicons (edit here to tune)
│   ├── main.py                  🌐 /health  /analyze  /batch
│   ├── train.py                 🏋️ trains and saves models
│   ├── benchmark*.py            📏 SemEval-14 + sentence_polarity benchmarks
│   ├── negation_ablation.py     🔬 proves negation handling helps
│   └── tests/                   ✅ pytest suite
├── frontend/                    ⚛️ Next.js 16 PWA
│   ├── app/                     pages: Analyze, Dataset, Offline
│   ├── components/              gauges, heatmap, token view, charts
│   └── public/sw.js             service worker (offline support)
├── docker-compose.yml           🐳 run everything locally
└── DEPLOY.md                    🌐 Vercel + container host guide
```

---

## 🚀 Quick Start

### Option A: Docker (fastest)

```bash
# 1. train the models once (see step 1 below), then
docker compose up --build
# API  -> http://localhost:8000     App -> http://localhost:3000
```

### Option B: Run it by hand

**1️⃣ Backend**

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
python -m nltk.downloader punkt punkt_tab vader_lexicon opinion_lexicon

# train from a CSV that has "Reviews" and "Rating" columns
python train.py --csv /path/to/Amazon_Unlocked_Mobile.csv --out models

pytest -q                                    # optional
MODEL_DIR=models ALLOWED_ORIGINS=http://localhost:3000 uvicorn main:app --port 8000
```

**2️⃣ Frontend**

```bash
cd frontend
cp .env.example .env.local        # set NEXT_PUBLIC_API_URL=http://localhost:8000
npm install
npm run icons                     # one-off: generate PWA icons
npm run dev                       # http://localhost:3000
```

> 💡 `NEXT_PUBLIC_API_URL` is baked in at **build** time. Change it, then rebuild.

### ⚙️ Backend configuration

| Variable | Default | Meaning |
|---|---|---|
| `MODEL_DIR` | `models` | folder written by `train.py` |
| `ALLOWED_ORIGINS` | `http://localhost:3000` | comma-separated frontend origins (CORS) |
| `MAX_UPLOAD_MB` | `25` | CSV size limit |
| `MAX_ROWS_HARD` | `10000` | server-side cap on rows per batch |
| `RATE_LIMIT_PER_MIN` | `120` | per-IP POST limit, `0` disables |

---

## 🔌 API

| Method | Endpoint | What it does |
|---|---|---|
| `GET` | `/health` | status, whether models are loaded, calibrated or heuristic confidence |
| `POST` | `/analyze` | one review → overall sentiment + aspects + traces |
| `POST` | `/batch` | CSV upload → dashboard-ready aggregates |

```bash
curl -X POST http://localhost:8000/analyze \
  -H "Content-Type: application/json" \
  -d '{"review": "Love the display but the battery does not last", "compare": true}'
```

The Dataset page auto-detects `Product Name`, `Brand Name`, `Rating`, `Price`, `Review Votes`. Each extra column unlocks another view, and a text-only CSV still works.

---

## 🌐 Deploy

| Part | Where | Notes |
|---|---|---|
| 🎨 Frontend | **Vercel** | root directory `frontend`, set `NEXT_PUBLIC_API_URL` |
| 🧠 Backend | **Render / Railway / Fly.io / Hugging Face Spaces** | Docker, models baked into the image, set `ALLOWED_ORIGINS` |

Full step-by-step guide and troubleshooting table: **[DEPLOY.md](DEPLOY.md)**.

---

## 🗺️ Roadmap

- [ ] Hand-label ~300 phone-review clauses to measure implicit aspect detection on real data
- [ ] Fine-tune a small transformer head and compare it against the interpretable engine
- [ ] Multilingual aspect lexicons
- [ ] Trend-over-time view for uploaded datasets

---

## 👥 Contributors

Thanks to everyone who built this. 💙

<table align="center">
  <tr>
    <td align="center" width="170">
      <a href="https://github.com/arnav-rath11">
        <img src="https://github.com/arnav-rath11.png?size=200" width="110" style="border-radius:50%" alt="Blink" />
        <br /><sub><b>Blink</b></sub>
      </a>
      <br />💻 🧠 🎨
    </td>
    <td align="center" width="170">
      <a href="https://github.com/DhanushMadhyasta">
        <img src="https://github.com/DhanushMadhyasta.png?size=200" width="110" style="border-radius:50%" alt="Dhanush Madhyasta" />
        <br /><sub><b>Dhanush Madhyasta</b></sub>
      </a>
      <br />💻 🧪
    </td>
  </tr>
</table>

<sub>💻 code · 🧠 ML / algorithm · 🎨 design · 🧪 testing</sub>

Want to join them? See [Contributing](#-contributing). Everyone who opens a PR shows up here:

<a href="https://github.com/arnav-rath11/YOUR-REPO-NAME/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=arnav-rath11/YOUR-REPO-NAME" alt="Contributors" />
</a>

---

## 🤝 Contributing

1. Fork the repo and create a branch: `git checkout -b feat/my-idea`
2. Add tests in `backend/tests/` and run `pytest -q`
3. Tune rules in `lexicon.py` rather than hard-coding in the engine
4. Re-run `python negation_ablation.py` to be sure you did not regress negation handling
5. Open a Pull Request describing *what changed and what the benchmark says*

## 📜 Acknowledgements

- **SemEval-2014 Task 4** (Pontiki et al.) for the human-labelled aspect data
- **Hu & Liu (2004)** opinion lexicon and **VADER** (Hutto & Gilbert) for sentiment words
- **Das & Chen (2001)** for the negation-marking idea
- Guo et al. (2017) for temperature scaling

<div align="center">

### ⭐ If ABSA Studio helped you, drop a star. It keeps the project alive!

*Built with ☕, scikit-learn and a healthy fear of the word "not".*

</div>
