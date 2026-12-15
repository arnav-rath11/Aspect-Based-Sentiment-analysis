"use client";

import Papa from "papaparse";
import { useEffect, useMemo, useRef, useState } from "react";
import BestWorst from "@/components/BestWorst";
import { AspectStack, ConfidenceHist, GroupRadar, OverallDonut, PriceBandsChart, RatingStack } from "@/components/charts";
import Heatmap from "@/components/Heatmap";
import { analyzeBatch, ApiError, type BatchParams } from "@/lib/api";
import { LABEL_BADGE, pct, prettyAspect } from "@/lib/labels";
import type { BatchResponse, ColumnKey } from "@/lib/types";

const MAX_FILE_MB = 25;

const GUESS: Record<ColumnKey, RegExp> = {
  text: /^(reviews?|review[_ ]?text|text|comment|content|body)$/i,
  product: /product|title|asin/i,
  brand: /brand|manufacturer/i,
  rating: /^(rating|stars?|score)/i,
  price: /price/i,
  votes: /vote|helpful/i,
};

const FIELDS: { key: ColumnKey; label: string; required?: boolean }[] = [
  { key: "text", label: "Review text", required: true },
  { key: "product", label: "Product" },
  { key: "brand", label: "Brand" },
  { key: "rating", label: "Star rating" },
  { key: "price", label: "Price" },
  { key: "votes", label: "Review votes" },
];

type Mapping = Record<ColumnKey, string>;
const EMPTY: Mapping = { text: "", product: "", brand: "", rating: "", price: "", votes: "" };

function download(name: string, text: string) {
  const url = URL.createObjectURL(new Blob([text], { type: "text/csv;charset=utf-8" }));
  const a = Object.assign(document.createElement("a"), { href: url, download: name });
  a.click();
  URL.revokeObjectURL(url);
}

function Section({ title, hint, children }: { title: string; hint?: string; children: React.ReactNode }) {
  return (
    <div className="card space-y-3">
      <div>
        <h2 className="font-semibold">{title}</h2>
        {hint && <p className="text-xs text-slate-500">{hint}</p>}
      </div>
      {children}
    </div>
  );
}

export default function BatchPage() {
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [columns, setColumns] = useState<string[]>([]);
  const [map, setMap] = useState<Mapping>(EMPTY);
  const [maxRows, setMaxRows] = useState(3000);
  const [useImplicit, setUseImplicit] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [data, setData] = useState<BatchResponse | null>(null);
  const [groupKind, setGroupKind] = useState<"brand" | "product">("brand");
  const [group, setGroup] = useState("");
  const [aspectFilter, setAspectFilter] = useState("all");
  const [hasSample, setHasSample] = useState(false);

  // Show the "Try sample data" button only if a showcase file was deployed at /sample.csv.
  useEffect(() => {
    fetch("/sample.csv", { method: "HEAD" }).then((r) => setHasSample(r.ok)).catch(() => setHasSample(false));
  }, []);

  async function loadSample() {
    try {
      const res = await fetch("/sample.csv");
      if (!res.ok) throw new Error();
      pick(new File([await res.blob()], "sample.csv", { type: "text/csv" }));
    } catch {
      setError("Could not load the sample file.");
    }
  }

  function pick(f: File | undefined) {
    if (!f) return;
    setError(null);
    setData(null);
    if (f.size > MAX_FILE_MB * 1024 * 1024) return setError(`File is larger than ${MAX_FILE_MB} MB.`);
    Papa.parse<string[]>(f, {
      preview: 1,
      complete: (res) => {
        const cols = (res.data[0] ?? []).map((c) => String(c).trim()).filter(Boolean);
        if (!cols.length) return setError("Could not read a header row from this file.");
        setFile(f);
        setColumns(cols);
        const next = { ...EMPTY };
        for (const { key } of FIELDS) next[key] = cols.find((c) => GUESS[key].test(c)) ?? "";
        if (!next.text) next.text = cols[0];
        setMap(next);
      },
      error: () => setError("Could not read this file as CSV."),
    });
  }

  async function run() {
    if (!file || loading) return;
    setLoading(true);
    setError(null);
    const params: BatchParams = {
      column: map.text, product: map.product, brand: map.brand, rating: map.rating,
      price: map.price, votes: map.votes, maxRows, useImplicit,
    };
    try {
      const res = await analyzeBatch(file, params);
      setData(res);
      const kind = res.brands.length ? "brand" : "product";
      setGroupKind(kind);
      setGroup((kind === "brand" ? res.brands : res.products)[0]?.name ?? "");
      setAspectFilter("all");
    } catch (err) {
      setError(err instanceof ApiError ? err.message : "Something went wrong.");
    } finally {
      setLoading(false);
    }
  }

  const groups = data ? (groupKind === "brand" ? data.brands : data.products) : [];
  const rows = useMemo(
    () => (data ? data.rows.filter((r) => aspectFilter === "all" || aspectFilter in r.aspects) : []),
    [data, aspectFilter],
  );

  function exportCsv() {
    if (!data) return;
    const out = data.rows.map((r) => ({
      review: r.review, product: r.product, brand: r.brand, rating: r.rating, votes: r.votes,
      overall: r.overall, overall_confidence: r.overall_confidence,
      aspects: Object.entries(r.aspects).map(([a, v]) => `${a}:${v.label}(${pct(v.confidence)}${v.implicit ? ",implicit" : ""})`).join(" | "),
    }));
    download("absa_results.csv", Papa.unparse(out));
  }

  const implicitTotal = data?.aspects.reduce((s, a) => s + a.implicit, 0) ?? 0;
  const negatedTotal = data?.aspects.reduce((s, a) => s + a.negated, 0) ?? 0;
  const hasRating = !!data && Object.keys(data.rating_matrix).length > 0;
  const bestWorst = data?.best_worst[groupKind] ?? {};

  return (
    <div className="space-y-8">
      <section className="space-y-2">
        <h1 className="text-3xl font-bold tracking-tight">Analyze a dataset</h1>
        <p className="text-slate-400">
          Upload a CSV of reviews. Product, brand, star rating, price and votes are detected automatically and unlock extra views.
          Processing happens on your server and the file is not stored.
        </p>
      </section>

      <section className="card space-y-4">
        <div
          className="grid cursor-pointer place-items-center rounded-xl border-2 border-dashed border-white/15 px-4 py-10 text-center transition hover:border-sky-400/60"
          onClick={() => input.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => { e.preventDefault(); pick(e.dataTransfer.files[0]); }}
          role="button" tabIndex={0}
          onKeyDown={(e) => { if (e.key === "Enter" || e.key === " ") input.current?.click(); }}
        >
          <p className="font-medium">{file ? file.name : "Drop a CSV here, or tap to choose"}</p>
          <p className="mt-1 text-xs text-slate-500">{file ? `${(file.size / 1024 / 1024).toFixed(1)} MB · ${columns.length} columns` : `Up to ${MAX_FILE_MB} MB`}</p>
          <input ref={input} type="file" accept=".csv,text/csv" className="hidden" onChange={(e) => pick(e.target.files?.[0])} />
        </div>

        {hasSample && !file && (
          <button className="btn btn-ghost" onClick={loadSample}>Or try the sample dataset</button>
        )}

        {file && (
          <>
            <div className="grid gap-4 sm:grid-cols-3">
              {FIELDS.map(({ key, label, required }) => (
                <label key={key} className="space-y-1 text-sm text-slate-300">
                  {label}{required ? " *" : ""}
                  <select className="field" value={map[key]} onChange={(e) => setMap((m) => ({ ...m, [key]: e.target.value }))}>
                    {!required && <option value="">Not in this file</option>}
                    {columns.map((c) => <option key={c}>{c}</option>)}
                  </select>
                </label>
              ))}
            </div>
            <div className="flex flex-wrap items-end gap-6">
              <label className="space-y-1 text-sm text-slate-300">Max reviews
                <input type="number" min={100} max={10000} step={100} className="field !w-36" value={maxRows}
                       onChange={(e) => setMaxRows(Math.max(100, Math.min(10000, Number(e.target.value) || 3000)))} />
              </label>
              <label className="flex items-center gap-2 pb-2.5 text-sm text-slate-300">
                <input type="checkbox" className="h-4 w-4 accent-sky-500" checked={useImplicit} onChange={(e) => setUseImplicit(e.target.checked)} />
                Implicit aspects
              </label>
            </div>
          </>
        )}

        <div className="flex items-center gap-3">
          <button className="btn btn-primary" disabled={!file || loading} onClick={run}>
            {loading ? "Analyzing… this can take a minute" : "Run analysis"}
          </button>
          {loading && <span className="h-2 w-2 animate-ping rounded-full bg-sky-400" aria-hidden />}
        </div>
        {error && <p role="alert" className="rounded-lg bg-red-500/10 px-3 py-2 text-sm text-red-300">{error}</p>}
      </section>

      {data && (
        <section className="space-y-6" aria-live="polite">
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-5">
            {[
              ["Reviews analyzed", data.n_reviews.toLocaleString(), data.n_available > data.n_reviews ? `sampled from ${data.n_available.toLocaleString()}` : "all rows"],
              ["Aspects found", String(data.aspects.length), `${data.aspects.reduce((s, a) => s + a.mentions, 0).toLocaleString()} mentions`],
              ["Implicit aspects", implicitTotal.toLocaleString(), "no keyword needed"],
              ["Negations handled", negatedTotal.toLocaleString(), "polarity flipped"],
              hasRating
                ? ["Stars vs text mismatch", pct(data.mismatch.count / Math.max(1, data.mismatch.rated)), `${data.mismatch.count} reviews`]
                : ["Uncertain reviews", pct(data.uncertain_overall / Math.max(1, data.n_reviews)), `${data.elapsed_s}s server time`],
            ].map(([k, v, sub]) => (
              <div key={k} className="card !p-4">
                <p className="text-xs uppercase tracking-wide text-slate-400">{k}</p>
                <p className="mt-1 text-2xl font-bold">{v}</p>
                <p className="text-xs text-slate-500">{sub}</p>
              </div>
            ))}
          </div>

          {data.insights.length > 0 && (
            <Section title="Key insights" hint="Generated from this dataset; every figure comes from the charts below.">
              <ul className="space-y-2">
                {data.insights.map((t, i) => (
                  <li key={i} className="flex gap-3 text-sm text-slate-200">
                    <span className="mt-1.5 h-2 w-2 shrink-0 rounded-full bg-gradient-to-br from-sky-400 to-violet-400" />
                    {t}
                  </li>
                ))}
              </ul>
            </Section>
          )}

          <div className="grid gap-6 lg:grid-cols-3">
            <div className="card lg:col-span-1"><h2 className="font-semibold">Overall sentiment</h2><OverallDonut counts={data.overall_counts} /></div>
            <div className="card lg:col-span-2"><h2 className="font-semibold">Aspect sentiment mix</h2><AspectStack aspects={data.aspects} /></div>
          </div>

          {hasRating && (
            <div className="grid gap-6 lg:grid-cols-2">
              <Section title="Star rating vs what the text says" hint="If the model reads the text like the reviewer rated it, each star bar is dominated by one colour.">
                <RatingStack matrix={data.rating_matrix} />
              </Section>
              <Section title="Ratings that disagree with the text" hint="High-confidence cases: 4–5★ reviews that read negative, or 1–2★ that read positive. Often sarcasm, mis-clicks or mixed reviews.">
                {data.mismatch.examples.length === 0 ? (
                  <p className="text-sm text-slate-500">None found. Ratings and text agree.</p>
                ) : (
                  <ul className="max-h-72 divide-y divide-white/5 overflow-y-auto pr-1">
                    {data.mismatch.examples.map((m, i) => (
                      <li key={i} className="space-y-1 py-2">
                        <p className="text-sm text-slate-200">{m.review}</p>
                        <p className="flex flex-wrap gap-2 text-xs">
                          <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-amber-200">{m.rating}★ rating</span>
                          <span className="rounded-full bg-white/10 px-2 py-0.5">reads {m.predicted.toLowerCase()} · {pct(m.confidence)}</span>
                          {m.votes > 0 && <span className="text-slate-500">{m.votes} {m.votes === 1 ? "vote" : "votes"}</span>}
                        </p>
                      </li>
                    ))}
                  </ul>
                )}
              </Section>
            </div>
          )}

          {(data.brands.length > 0 || data.products.length > 0) && (
            <Section title={`${groupKind === "brand" ? "Brand" : "Product"} scorecard`} hint="Average aspect score (0–5) per group. Green is better. Dashes mean fewer than 2 mentions.">
              <div className="flex flex-wrap gap-2">
                {(["brand", "product"] as const).map((k) => {
                  const available = (k === "brand" ? data.brands : data.products).length > 0;
                  return (
                    <button key={k} disabled={!available}
                            className={`btn !py-1.5 ${groupKind === k ? "btn-primary" : "btn-ghost"}`}
                            onClick={() => { setGroupKind(k); setGroup((k === "brand" ? data.brands : data.products)[0]?.name ?? ""); }}>
                      By {k}
                    </button>
                  );
                })}
              </div>
              <Heatmap groups={groups} aspects={data.aspects} label={groupKind === "brand" ? "Brand" : "Product"} />
            </Section>
          )}

          {groups.length > 0 && (
            <div className="grid gap-6 lg:grid-cols-2">
              <Section title={`Best and worst ${groupKind}s per aspect`} hint="Needs enough mentions per group; the number in brackets is the mention count.">
                <BestWorst data={bestWorst} />
              </Section>
              <Section title="Compare with the average">
                <select className="field !w-auto !py-1.5" value={group} onChange={(e) => setGroup(e.target.value)} aria-label="Group">
                  {groups.map((g) => <option key={g.name} value={g.name}>{g.name}</option>)}
                </select>
                <GroupRadar aspects={data.aspects} groups={groups} group={group} />
              </Section>
            </div>
          )}

          {data.price_bands.length > 0 && (
            <Section title="Does price change sentiment?" hint="Reviews split into price quartiles.">
              <div className="grid gap-6 lg:grid-cols-2">
                <PriceBandsChart bands={data.price_bands} />
                <div className="overflow-x-auto">
                  <table className="w-full text-left text-sm">
                    <thead className="text-xs uppercase text-slate-400"><tr>
                      <th className="py-2 pr-4">Price band</th><th className="pr-4">Reviews</th><th className="pr-4">Positive</th>
                      <th className="pr-4">Avg stars</th><th>Aspect score</th></tr></thead>
                    <tbody>{data.price_bands.map((b) => (
                      <tr key={b.label} className="border-t border-white/5">
                        <td className="py-2 pr-4 font-medium">{b.label}</td><td className="pr-4 tabular-nums">{b.reviews}</td>
                        <td className="pr-4 tabular-nums">{pct(b.positive_share)}</td>
                        <td className="pr-4 tabular-nums">{b.mean_rating ?? "–"}</td>
                        <td className="tabular-nums">{b.mean_aspect_score ?? "–"}</td></tr>))}</tbody>
                  </table>
                </div>
              </div>
            </Section>
          )}

          {data.helpful_complaints.length > 0 && (
            <Section title="Most helpful complaints" hint="Negative aspect mentions from reviews that other buyers voted helpful.">
              <ul className="divide-y divide-white/5">
                {data.helpful_complaints.map((c, i) => (
                  <li key={i} className="flex flex-col gap-1 py-2 sm:flex-row sm:items-center sm:justify-between">
                    <span className="text-sm text-slate-200">{c.review}</span>
                    <span className="flex shrink-0 items-center gap-2 text-xs">
                      <span className="text-slate-400">{prettyAspect(c.aspect)}</span>
                      <span className={`rounded-full px-2 py-0.5 capitalize ring-1 ${LABEL_BADGE[c.label]}`}>{c.label}</span>
                      <span className="rounded-full bg-white/10 px-2 py-0.5 tabular-nums">{c.votes} {c.votes === 1 ? "vote" : "votes"}</span>
                    </span>
                  </li>))}
              </ul>
            </Section>
          )}

          <div className="grid gap-6 lg:grid-cols-2">
            <Section title="Confidence distribution" hint="Red bars are mentions below 50% confidence and are good candidates for human review.">
              <ConfidenceHist hist={data.confidence_hist} />
            </Section>
            <Section title="Aspect summary" hint="Weighted score gives reviews with more helpful votes more weight.">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-sm">
                  <thead className="text-xs uppercase text-slate-400"><tr>
                    <th className="py-2 pr-3">Aspect</th><th className="pr-3">Mentions</th><th className="pr-3">Avg</th>
                    <th className="pr-3">Weighted</th><th className="pr-3">Conf.</th><th className="pr-3">Impl.</th><th>Neg.</th></tr></thead>
                  <tbody>{data.aspects.map((a) => (
                    <tr key={a.aspect} className="border-t border-white/5">
                      <td className="py-2 pr-3 font-medium">{prettyAspect(a.aspect)}</td><td className="pr-3 tabular-nums">{a.mentions}</td>
                      <td className="pr-3 tabular-nums">{a.mean_score.toFixed(2)}</td><td className="pr-3 tabular-nums">{a.weighted_score.toFixed(2)}</td>
                      <td className="pr-3 tabular-nums">{pct(a.mean_confidence)}</td><td className="pr-3 tabular-nums">{a.implicit}</td>
                      <td className="tabular-nums">{a.negated}</td></tr>))}</tbody>
                </table>
              </div>
            </Section>
          </div>

          {data.low_confidence.length > 0 && (
            <Section title="Needs human review">
              <ul className="divide-y divide-white/5">
                {data.low_confidence.slice(0, 10).map((r, i) => (
                  <li key={i} className="flex flex-col gap-1 py-2 sm:flex-row sm:items-center sm:justify-between">
                    <span className="text-sm text-slate-300">{r.review}</span>
                    <span className="flex shrink-0 items-center gap-2 text-xs">
                      <span className="text-slate-400">{prettyAspect(r.aspect)}</span>
                      <span className={`rounded-full px-2 py-0.5 capitalize ring-1 ${LABEL_BADGE[r.label]}`}>{r.label}</span>
                      <span className="tabular-nums text-red-300">{pct(r.confidence)}</span>
                    </span>
                  </li>))}
              </ul>
            </Section>
          )}

          <div className="card space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <h2 className="font-semibold">Reviews ({rows.length})</h2>
              <div className="flex gap-2">
                <select className="field !w-auto !py-1.5" value={aspectFilter} onChange={(e) => setAspectFilter(e.target.value)} aria-label="Filter by aspect">
                  <option value="all">All aspects</option>
                  {data.aspects.map((a) => <option key={a.aspect} value={a.aspect}>{prettyAspect(a.aspect)}</option>)}
                </select>
                <button className="btn btn-ghost !py-1.5" onClick={exportCsv}>Export CSV</button>
              </div>
            </div>
            <ul className="max-h-[28rem] divide-y divide-white/5 overflow-y-auto pr-1">
              {rows.slice(0, 100).map((r, i) => (
                <li key={i} className="space-y-1.5 py-3">
                  <p className="text-sm text-slate-200">{r.review}</p>
                  <p className="flex flex-wrap items-center gap-1.5 text-xs">
                    {r.brand && <span className="rounded-full bg-sky-500/15 px-2 py-0.5 text-sky-300">{r.brand}</span>}
                    {r.rating !== null && <span className="rounded-full bg-amber-500/15 px-2 py-0.5 text-amber-200">{r.rating}★</span>}
                    <span className="rounded-full bg-white/10 px-2 py-0.5">{r.overall} {pct(r.overall_confidence)}</span>
                    {Object.entries(r.aspects).map(([a, v]) => (
                      <span key={a} className={`rounded-full px-2 py-0.5 capitalize ring-1 ${LABEL_BADGE[v.label]}`}>
                        {prettyAspect(a)}: {v.label} · {pct(v.confidence)}{v.implicit ? " · implicit" : ""}
                      </span>))}
                  </p>
                </li>))}
            </ul>
          </div>
        </section>
      )}
    </div>
  );
}
