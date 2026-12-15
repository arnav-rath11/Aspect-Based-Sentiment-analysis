"""Create a small showcase CSV (stratified by star rating) for the 'Try sample data' button.

    python scripts/make_sample.py --csv Amazon_Unlocked_Mobile.csv --rows 2000 --out ../frontend/public/sample.csv

Check the dataset's licence before publishing a sample of it on a public site.
"""
import argparse

import pandas as pd


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--rows", type=int, default=2000)
    ap.add_argument("--out", default="../frontend/public/sample.csv")
    ap.add_argument("--rating-col", default="Rating")
    ap.add_argument("--review-col", default="Reviews")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=[args.review_col])
    if args.rating_col in df.columns:
        per = max(1, args.rows // df[args.rating_col].nunique())
        df = df.groupby(args.rating_col, group_keys=False).apply(lambda g: g.sample(min(len(g), per), random_state=42))
    else:
        df = df.sample(min(len(df), args.rows), random_state=42)
    df = df.sample(frac=1, random_state=42).head(args.rows)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
