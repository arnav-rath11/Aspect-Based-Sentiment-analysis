import { confidenceColor, pct } from "@/lib/labels";

export default function ConfidenceBar({ value, showLabel = true }: { value: number; showLabel?: boolean }) {
  const level = value >= 0.75 ? "High" : value >= 0.5 ? "Medium" : "Low";
  return (
    <div className="flex items-center gap-2" role="meter" aria-valuemin={0} aria-valuemax={1} aria-valuenow={value}
         aria-label={`Confidence ${pct(value)} (${level})`}>
      <div className="h-2 flex-1 overflow-hidden rounded-full bg-white/10">
        <div className="h-full rounded-full transition-all duration-700"
             style={{ width: `${Math.max(2, value * 100)}%`, background: confidenceColor(value) }} />
      </div>
      {showLabel && (
        <span className="w-24 shrink-0 text-right text-xs tabular-nums text-slate-300">
          {pct(value)} · {level}
        </span>
      )}
    </div>
  );
}
