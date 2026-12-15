"use client";

import { useEffect, useState } from "react";
import AspectCard from "@/components/AspectCard";
import Gauge from "@/components/Gauge";
import TokenView from "@/components/TokenView";
import { analyze, ApiError } from "@/lib/api";
import { useHistory } from "@/lib/history";
import { pct } from "@/lib/labels";
import type { AnalyzeResponse } from "@/lib/types";

const EXAMPLES = [
  "The battery is not bad at all.",
  "Never had a bad battery, but the camera isn't great.",
  "Dies by noon every day and the screen is awful.",
  "Camera is good but the battery is terrible.",
  "Won't turn on after two weeks.",
];

const SENTIMENT_STYLE = {
  Positive: "text-emerald-300",
  Neutral: "text-yellow-200",
  Negative: "text-red-300",
} as const;

export default function AnalyzePage() {
  const [review, setReview] = useState("");
  const [useImplicit, setUseImplicit] = useState(true);
  const [compare, setCompare] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [shownReview, setShownReview] = useState("");
  const [online, setOnline] = useState(true);
  const history = useHistory();

  useEffect(() => {
    const update = () => setOnline(navigator.onLine);
    update();
    window.addEventListener("online", update);
    window.addEventListener("offline", update);
    return () => {
      window.removeEventListener("online", update);
      window.removeEventListener("offline", update);
    };
  }, []);

  async function run(text = review) {
    const trimmed = text.trim();
    if (!trimmed || loading) return;
    setLoading(true);
    setError(null);
    try {
      const res = await analyze(trimmed, { useImplicit, compare });
      setResult(res);
      setShownReview(trimmed);
      history.add(trimmed, res);
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  const aspects = result ? Object.values(result.aspects).sort((a, b) => b.confidence - a.confidence) : [];

  return (
    <div className="space-y-8">
      <section className="space-y-2">
        <h1 className="text-3xl font-bold tracking-tight sm:text-4xl">
          Understand <span className="bg-gradient-to-r from-sky-400 to-violet-400 bg-clip-text text-transparent">what customers mean</span>
        </h1>
        <p className="max-w-2xl text-slate-400">
          Per-aspect sentiment with negation handling, a confidence meter, and aspects detected even when never named.
        </p>
      </section>

      <section className="card space-y-4">
        <label htmlFor="review" className="text-sm font-medium text-slate-300">Paste a product review</label>
        <textarea id="review" className="field min-h-32 resize-y" maxLength={5000} value={review}
                  onChange={(e) => setReview(e.target.value)}
                  onKeyDown={(e) => { if ((e.metaKey || e.ctrlKey) && e.key === "Enter") run(); }}
                  placeholder="e.g. Not bad at all, battery lasts forever but the speaker is weak." />
        <div className="flex flex-wrap gap-2">
          {EXAMPLES.map((ex) => (
            <button key={ex} className="btn btn-ghost !px-3 !py-1.5 text-xs font-normal"
                    onClick={() => { setReview(ex); run(ex); }}>{ex}</button>
          ))}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div className="flex flex-wrap gap-5 text-sm text-slate-300">
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={useImplicit} onChange={(e) => setUseImplicit(e.target.checked)} className="h-4 w-4 accent-sky-500" />
              Detect implicit aspects
            </label>
            <label className="flex items-center gap-2">
              <input type="checkbox" checked={compare} onChange={(e) => setCompare(e.target.checked)} className="h-4 w-4 accent-violet-500" />
              Compare with original rules
            </label>
          </div>
          <button className="btn btn-primary" disabled={!review.trim() || loading || !online} onClick={() => run()}>
            {loading ? "Analyzing…" : online ? "Analyze" : "Offline"}
          </button>
        </div>
        {!online && <p className="text-sm text-amber-300">You are offline. New analyses need the server, but your history below still works.</p>}
        {error && <p role="alert" className="rounded-lg bg-red-500/10 px-3 py-2 text-sm text-red-300">{error}</p>}
      </section>

      {result && (
        <section className="space-y-6" aria-live="polite">
          <div className="card grid gap-6 sm:grid-cols-[auto_1fr] sm:items-center">
            <Gauge value={result.overall.confidence} caption="Overall confidence" />
            <div className="space-y-3">
              <p className="text-sm text-slate-400">Overall sentiment</p>
              <p className={`text-3xl font-bold ${SENTIMENT_STYLE[result.overall.label]}`}>
                {result.overall.label}
                {result.overall.uncertain && <span className="ml-3 rounded-full bg-amber-500/15 px-3 py-1 align-middle text-xs font-semibold text-amber-300">⚠ uncertain</span>}
              </p>
              <ul className="space-y-1.5 text-xs text-slate-400">
                {Object.entries(result.overall.probabilities).map(([k, v]) => (
                  <li key={k} className="flex items-center gap-2">
                    <span className="w-16">{k}</span>
                    <span className="h-1.5 flex-1 overflow-hidden rounded-full bg-white/10"><span className="block h-full rounded-full bg-slate-300/70" style={{ width: pct(v) }} /></span>
                    <span className="w-10 text-right tabular-nums">{pct(v)}</span>
                  </li>
                ))}
              </ul>
              <p className="text-xs text-slate-500">Analyzed in {result.elapsed_ms} ms</p>
            </div>
          </div>

          <div>
            <h2 className="mb-3 text-lg font-semibold">Aspects</h2>
            {aspects.length === 0 ? (
              <p className="card text-sm text-slate-400">No product aspects were detected in this review.</p>
            ) : (
              <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {aspects.map((a) => <AspectCard key={a.aspect} r={a} showCompare={compare} />)}
              </div>
            )}
          </div>

          <div className="card space-y-3">
            <h2 className="text-lg font-semibold">How the engine read it</h2>
            <p className="text-sm text-slate-400">&ldquo;{shownReview}&rdquo;</p>
            <TokenView clauses={result.explain} />
          </div>
        </section>
      )}

      {history.items.length > 0 && (
        <section className="space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-lg font-semibold">Recent analyses <span className="text-xs font-normal text-slate-500">(saved on this device, works offline)</span></h2>
            <button className="btn btn-ghost !py-1.5 text-xs" onClick={history.clear}>Clear</button>
          </div>
          <ul className="grid gap-3 sm:grid-cols-2">
            {history.items.slice(0, 8).map((h) => (
              <li key={h.id} className="card flex items-start justify-between gap-3 !p-4">
                <button className="text-left" onClick={() => { setReview(h.review); setShownReview(h.review); setResult(h.result); window.scrollTo({ top: 0, behavior: "smooth" }); }}>
                  <p className="line-clamp-2 text-sm text-slate-200">{h.review}</p>
                  <p className="mt-1 text-xs text-slate-500">
                    {h.result.overall.label} · {Object.keys(h.result.aspects).length} aspects · {new Date(h.ts).toLocaleString()}
                  </p>
                </button>
                <button aria-label="Delete" className="text-slate-500 hover:text-red-300" onClick={() => history.remove(h.id)}>✕</button>
              </li>
            ))}
          </ul>
        </section>
      )}
    </div>
  );
}
