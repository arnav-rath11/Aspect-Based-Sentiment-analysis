"use client";

import { useState } from "react";
import { LABEL_BADGE, prettyAspect } from "@/lib/labels";
import type { AspectResult } from "@/lib/types";
import ConfidenceBar from "./ConfidenceBar";

export default function AspectCard({ r, showCompare }: { r: AspectResult; showCompare: boolean }) {
  const [open, setOpen] = useState(false);
  const changed = showCompare && r.legacy_label && r.legacy_label !== r.label;
  return (
    <article className="card space-y-3">
      <header className="flex items-start justify-between gap-2">
        <div>
          <h3 className="font-semibold">{prettyAspect(r.aspect)}</h3>
          <p className="mt-0.5 flex flex-wrap gap-1.5 text-[11px] text-slate-400">
            {r.implicit && <span className="rounded bg-fuchsia-500/15 px-1.5 py-0.5 text-fuchsia-300">implicit</span>}
            {r.negated && <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-amber-300">negation</span>}
            {r.mentions > 1 && <span className="rounded bg-white/10 px-1.5 py-0.5">{r.mentions} mentions</span>}
          </p>
        </div>
        <span className={`rounded-full px-3 py-1 text-sm font-semibold capitalize ring-1 ${LABEL_BADGE[r.label]}`}>{r.label}</span>
      </header>

      <ConfidenceBar value={r.confidence} />

      {showCompare && (
        <p className={`rounded-lg px-3 py-2 text-xs ${changed ? "bg-emerald-500/10 text-emerald-200" : "bg-white/5 text-slate-400"}`}>
          Original rules said{" "}
          <strong className="capitalize">{r.legacy_label ?? "nothing (aspect not found)"}</strong>
          {changed ? " → the new engine corrects this." : r.legacy_label ? " → same result." : "."}
        </p>
      )}

      <button className="text-xs text-sky-300 hover:underline" onClick={() => setOpen((o) => !o)} aria-expanded={open}>
        {open ? "Hide" : "Show"} why
      </button>
      {open && (
        <ul className="space-y-1 rounded-lg bg-black/30 p-3 font-mono text-xs text-slate-300">
          {r.trace.map((t, i) => <li key={i}>{t}</li>)}
        </ul>
      )}
    </article>
  );
}
