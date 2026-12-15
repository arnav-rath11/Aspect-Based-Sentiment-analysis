"""Negation ablation on pooled SemEval-2014 mentions (Laptops train+test, Restaurants).

    python negation_ablation.py --data bench_data

Reports accuracy on ALL mentions and on clauses that contain a negation word, with paired-bootstrap 95% CIs
for 'negation on vs off'. Every row switches ONE component off so you can see what each one is worth.
"""
import argparse
from pathlib import Path

import numpy as np

import absa_engine as eng
import benchmark as B

FILES = ["Laptops_Train.xml.seg", "Laptops_Test_Gold.xml.seg", "Restaurants_Train.xml.seg"]


def accuracy_vector(data, gold):
    return np.array([B.predict_engine(d) for d in data]) == gold


def bootstrap_diff(a, b, idx, n=3000, seed=0):
    rng, diffs = np.random.RandomState(seed), []
    for _ in range(n):
        s = rng.choice(idx, len(idx))
        diffs.append(a[s].mean() - b[s].mean())
    return np.percentile(diffs, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="bench_data")
    args = ap.parse_args()
    data = [d for f in FILES for d in B.load_seg(Path(args.data) / f)]
    gold = np.array([d["gold"] for d in data])
    neg = np.array([B.has_negation(d) for d in data])
    neg_idx = np.where(neg)[0]
    print(f"{len(data)} aspect mentions pooled; {neg.sum()} clauses contain a negation word\n")
    print(f"{'variant':<40}{'all':>8}{'negation clauses':>20}")

    def run(label, **switches):
        saved = {k: getattr(eng, k) for k in switches}
        for k, v in switches.items():
            setattr(eng, k, v)
        ok = accuracy_vector(data, gold)
        for k, v in saved.items():
            setattr(eng, k, v)
        print(f"{label:<40}{ok.mean():>8.3f}{ok[neg].mean():>20.3f}")
        return ok

    full = run("full engine (shipped defaults)")
    off = run("negation OFF (scope = 0)", NEGATION_SCOPE=0)
    for sc in (1, 2, 3, 6, 8):
        run(f"scope = {sc} tokens", NEGATION_SCOPE=sc)
    run("no 'did not work' verb rule", EXPECTATION_VERBS=frozenset())
    run("no idioms", _IDIOMS=[])
    run("no scope barriers", SCOPE_BARRIERS=frozenset())
    run("+ implicit negators (fails to, lacks)", USE_IMPLICIT_NEGATORS=True)
    run("+ negative-prefix words (un-, in-)", USE_DERIVED_NEGATIVES=True)
    run("- absence rule (no DVD burner)", USE_ABSENCE_RULE=False)

    lo, hi = bootstrap_diff(full, off, neg_idx)
    print(f"\nNegation ON minus OFF on negation clauses: {full[neg].mean() - off[neg].mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")
    lo, hi = bootstrap_diff(full, off, np.arange(len(data)))
    print(f"Negation ON minus OFF on all mentions:     {full.mean() - off.mean():+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]")


if __name__ == "__main__":
    main()
