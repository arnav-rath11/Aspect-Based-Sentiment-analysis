import { prettyAspect } from "@/lib/labels";
import type { RankedGroup } from "@/lib/types";

type Entry = { best: RankedGroup[]; worst: RankedGroup[] };

function List({ items, tone }: { items: RankedGroup[]; tone: "good" | "bad" }) {
  if (!items.length) return <p className="text-xs text-slate-500">not enough data</p>;
  return (
    <ul className="space-y-1">
      {items.map((r) => (
        <li key={r.name} className="flex items-center justify-between gap-2 text-sm">
          <span className="truncate" title={r.name}>{r.name}</span>
          <span className={`shrink-0 tabular-nums ${tone === "good" ? "text-emerald-300" : "text-red-300"}`}>
            {r.score.toFixed(1)} <span className="text-xs text-slate-500">({r.n})</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

export default function BestWorst({ data }: { data: Record<string, Entry> }) {
  const aspects = Object.keys(data);
  if (!aspects.length) {
    return <p className="text-sm text-slate-500">Not enough mentions per group yet. Raise “Max reviews” to compare.</p>;
  }
  return (
    <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
      {aspects.map((a) => (
        <div key={a} className="rounded-xl border border-white/10 bg-black/20 p-4">
          <h3 className="mb-2 font-semibold">{prettyAspect(a)}</h3>
          <p className="mb-1 text-xs uppercase tracking-wide text-emerald-400/80">Best</p>
          <List items={data[a].best} tone="good" />
          <p className="mb-1 mt-3 text-xs uppercase tracking-wide text-red-400/80">Worst</p>
          <List items={data[a].worst} tone="bad" />
        </div>
      ))}
    </div>
  );
}
