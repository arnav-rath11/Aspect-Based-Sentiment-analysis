#!/usr/bin/env sh
# Downloads the SemEval-2014 ABSA files (via the ABSA-PyTorch repo) and NLTK corpora used by the benchmarks.
set -e
mkdir -p bench_data
BASE=https://raw.githubusercontent.com/songyouwei/ABSA-PyTorch/master/datasets/semeval14
for f in Laptops_Train.xml.seg Laptops_Test_Gold.xml.seg Restaurants_Train.xml.seg; do
  curl -fsSL "$BASE/$f" -o "bench_data/$f"
done
python -m nltk.downloader opinion_lexicon sentence_polarity punkt punkt_tab vader_lexicon
echo "Done. Run: python benchmark.py --data bench_data && python benchmark_overall.py"
