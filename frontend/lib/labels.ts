import type { Label } from "./types";

export const LABEL_COLOR: Record<Label, string> = {
  "very bad": "#ef4444",
  bad: "#f97316",
  avg: "#eab308",
  good: "#84cc16",
  great: "#22c55e",
  excellent: "#10b981",
};

export const LABEL_BADGE: Record<Label, string> = {
  "very bad": "bg-red-500/15 text-red-300 ring-red-500/30",
  bad: "bg-orange-500/15 text-orange-300 ring-orange-500/30",
  avg: "bg-yellow-500/15 text-yellow-200 ring-yellow-500/30",
  good: "bg-lime-500/15 text-lime-300 ring-lime-500/30",
  great: "bg-green-500/15 text-green-300 ring-green-500/30",
  excellent: "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30",
};

export const prettyAspect = (a: string) => a.replace(/_/g, " ").replace(/\b\w/g, (c) => c.toUpperCase());

export const pct = (x: number) => `${Math.round(x * 100)}%`;

export function confidenceColor(c: number) {
  return c >= 0.75 ? "#34d399" : c >= 0.5 ? "#fbbf24" : "#f87171";
}

/** Heat colour for a 0-5 aspect score: red -> amber -> green. */
export function heat(score: number | undefined) {
  if (score === undefined) return "transparent";
  const hue = Math.max(0, Math.min(5, score)) * 26;
  return `hsla(${hue}, 70%, 42%, 0.55)`;
}
