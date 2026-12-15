"""Cross-platform replacement for get_benchmarks.sh (works on Windows, Mac, Linux).

    python scripts/get_benchmarks.py
"""
import pathlib
import urllib.request

import nltk

BASE = "https://raw.githubusercontent.com/songyouwei/ABSA-PyTorch/master/datasets/semeval14"
FILES = ["Laptops_Train.xml.seg", "Laptops_Test_Gold.xml.seg", "Restaurants_Train.xml.seg"]


def main() -> None:
    out = pathlib.Path("bench_data")
    out.mkdir(exist_ok=True)
    for name in FILES:
        target = out / name
        if target.exists():
            print("already have", name)
            continue
        urllib.request.urlretrieve(f"{BASE}/{name}", target)
        print("downloaded", name)
    for pkg in ("punkt", "punkt_tab", "vader_lexicon", "opinion_lexicon", "sentence_polarity"):
        nltk.download(pkg, quiet=True)
    print("Done. Next: python benchmark.py --data bench_data")


if __name__ == "__main__":
    main()
