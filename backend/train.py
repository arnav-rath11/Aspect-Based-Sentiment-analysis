"""Train the models from the Amazon Unlocked Mobile CSV and save them for the API.

    python train.py --csv Amazon_Unlocked_Mobile.csv --out models
"""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

import absa_engine as eng


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="models")
    ap.add_argument("--review-col", default="Reviews")
    ap.add_argument("--rating-col", default="Rating")
    ap.add_argument("--implicit-reviews", type=int, default=120_000)
    ap.add_argument("--semeval-dir", default=None,
                    help="folder with Laptops_Train.xml.seg (see scripts/get_benchmarks.sh); "
                         "if given, a calibrated aspect-confidence model is trained from it")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=[args.review_col, args.rating_col])
    df["Sentiment"] = df[args.rating_col].map(lambda r: "Positive" if r >= 4 else "Neutral" if r == 3 else "Negative")
    X_train, X_test, y_train, y_test = train_test_split(
        df[args.review_col], df["Sentiment"], test_size=0.20, random_state=eng.SEED, stratify=df["Sentiment"])

    eng.overall_model = eng.OverallSentimentModel(seed=eng.SEED).fit(X_train, y_train)
    eng.overall_model.evaluate(X_test, y_test)

    texts, labels = eng.build_masked_dataset(X_train, n_reviews=args.implicit_reviews)
    eng.implicit_detector = eng.ImplicitAspectDetector(seed=eng.SEED).fit(texts, labels)

    if args.semeval_dir and (Path(args.semeval_dir) / "Laptops_Train.xml.seg").exists():
        import benchmark as bench
        eng.aspect_calibrator = bench.fit_confidence_calibrator(
            bench.load_seg(Path(args.semeval_dir) / "Laptops_Train.xml.seg"))
        print("Trained calibrated aspect confidence from SemEval-14 Laptops")
    else:
        print("No --semeval-dir: aspect confidence stays heuristic (uncalibrated)")

    eng.save_models(args.out)
    print("Saved models to", args.out)


if __name__ == "__main__":
    main()
