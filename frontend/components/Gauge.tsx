import { confidenceColor, pct } from "@/lib/labels";

/** Semicircle confidence gauge (pure SVG). */
export default function Gauge({ value, caption }: { value: number; caption: string }) {
  const r = 70;
  const arc = Math.PI * r;
  return (
    <figure className="flex flex-col items-center">
      <svg viewBox="0 0 180 105" className="w-44" role="img" aria-label={`${caption}: ${pct(value)}`}>
        <path d="M 20 90 A 70 70 0 0 1 160 90" fill="none" stroke="rgba(255,255,255,0.1)" strokeWidth="14" strokeLinecap="round" />
        <path d="M 20 90 A 70 70 0 0 1 160 90" fill="none" stroke={confidenceColor(value)} strokeWidth="14"
              strokeLinecap="round" strokeDasharray={`${arc * value} ${arc}`} style={{ transition: "stroke-dasharray 0.8s ease" }} />
        <text x="90" y="84" textAnchor="middle" className="fill-white text-[26px] font-bold">{pct(value)}</text>
      </svg>
      <figcaption className="-mt-1 text-xs uppercase tracking-wide text-slate-400">{caption}</figcaption>
    </figure>
  );
}
