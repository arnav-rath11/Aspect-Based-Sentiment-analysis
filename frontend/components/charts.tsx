"use client";

import {
  Bar, BarChart, CartesianGrid, Cell, Legend, Pie, PieChart, PolarAngleAxis, PolarGrid,
  PolarRadiusAxis, Radar, RadarChart, ResponsiveContainer, Tooltip, XAxis, YAxis,
} from "recharts";
import { LABEL_COLOR, prettyAspect } from "@/lib/labels";
import { SCALE, type BatchAspect, type BatchResponse, type GroupSummary } from "@/lib/types";

const AXIS = { fill: "#94a3b8", fontSize: 12 };
const TIP = { background: "#0f172a", border: "1px solid rgba(255,255,255,0.12)", borderRadius: 12, color: "#e2e8f0" };

const SENTIMENT_COLOR: Record<string, string> = { Positive: "#34d399", Neutral: "#fbbf24", Negative: "#f87171" };

export function OverallDonut({ counts }: { counts: Record<string, number> }) {
  const data = Object.entries(counts).map(([name, value]) => ({ name, value }));
  return (
    <ResponsiveContainer width="100%" height={240}>
      <PieChart>
        <Pie data={data} dataKey="value" nameKey="name" innerRadius={55} outerRadius={90} paddingAngle={3} stroke="none">
          {data.map((d) => <Cell key={d.name} fill={SENTIMENT_COLOR[d.name] ?? "#64748b"} />)}
        </Pie>
        <Tooltip contentStyle={TIP} />
        <Legend wrapperStyle={{ color: "#cbd5e1", fontSize: 12 }} />
      </PieChart>
    </ResponsiveContainer>
  );
}

export function AspectStack({ aspects }: { aspects: BatchAspect[] }) {
  const data = aspects.map((a) => ({ aspect: prettyAspect(a.aspect), ...a.labels }));
  return (
    <ResponsiveContainer width="100%" height={Math.max(260, aspects.length * 40)}>
      <BarChart data={data} layout="vertical" stackOffset="expand" margin={{ left: 24, right: 12 }}>
        <CartesianGrid horizontal={false} stroke="rgba(255,255,255,0.06)" />
        <XAxis type="number" tick={AXIS} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
        <YAxis type="category" dataKey="aspect" tick={AXIS} width={110} />
        <Tooltip contentStyle={TIP} cursor={{ fill: "rgba(255,255,255,0.04)" }} />
        <Legend wrapperStyle={{ color: "#cbd5e1", fontSize: 12 }} />
        {SCALE.map((l) => <Bar key={l} dataKey={l} stackId="s" fill={LABEL_COLOR[l]} name={l} />)}
      </BarChart>
    </ResponsiveContainer>
  );
}

export function ConfidenceHist({ hist }: { hist: number[] }) {
  const data = hist.map((count, i) => ({ bin: `${i * 10}–${i * 10 + 10}%`, count, low: i < 5 }));
  return (
    <ResponsiveContainer width="100%" height={220}>
      <BarChart data={data} margin={{ left: -10, right: 8 }}>
        <CartesianGrid vertical={false} stroke="rgba(255,255,255,0.06)" />
        <XAxis dataKey="bin" tick={{ ...AXIS, fontSize: 10 }} interval={0} angle={-30} textAnchor="end" height={50} />
        <YAxis tick={AXIS} />
        <Tooltip contentStyle={TIP} cursor={{ fill: "rgba(255,255,255,0.04)" }} />
        <Bar dataKey="count" radius={[6, 6, 0, 0]} name="aspect mentions">
          {data.map((d) => <Cell key={d.bin} fill={d.low ? "#f87171" : "#38bdf8"} />)}
        </Bar>
      </BarChart>
    </ResponsiveContainer>
  );
}

export function GroupRadar({ aspects, groups, group }: { aspects: BatchAspect[]; groups: GroupSummary[]; group: string }) {
  const g = groups.find((x) => x.name === group);
  if (!g) return null;
  const rows = aspects.map((a) => ({
    aspect: prettyAspect(a.aspect),
    [group]: g.scores[a.aspect] ?? 0,
    "All reviews": a.mean_score,
  }));
  return (
    <ResponsiveContainer width="100%" height={340}>
      <RadarChart data={rows} outerRadius="75%">
        <PolarGrid stroke="rgba(255,255,255,0.12)" />
        <PolarAngleAxis dataKey="aspect" tick={AXIS} />
        <PolarRadiusAxis domain={[0, 5]} tick={{ ...AXIS, fontSize: 10 }} angle={90} />
        <Radar name="All reviews" dataKey="All reviews" stroke="#94a3b8" fill="#94a3b8" fillOpacity={0.15} />
        <Radar name={group} dataKey={group} stroke="#a78bfa" fill="#a78bfa" fillOpacity={0.35} />
        <Legend wrapperStyle={{ color: "#cbd5e1", fontSize: 12 }} />
        <Tooltip contentStyle={TIP} />
      </RadarChart>
    </ResponsiveContainer>
  );
}

/** Share of each predicted sentiment within every star rating: does the text agree with the stars? */
export function RatingStack({ matrix }: { matrix: BatchResponse["rating_matrix"] }) {
  const data = Object.entries(matrix).map(([star, v]) => ({ star: `${star}★`, ...v }));
  return (
    <ResponsiveContainer width="100%" height={260}>
      <BarChart data={data} stackOffset="expand" margin={{ left: -8, right: 8 }}>
        <CartesianGrid vertical={false} stroke="rgba(255,255,255,0.06)" />
        <XAxis dataKey="star" tick={AXIS} />
        <YAxis tick={AXIS} tickFormatter={(v: number) => `${Math.round(v * 100)}%`} />
        <Tooltip contentStyle={TIP} cursor={{ fill: "rgba(255,255,255,0.04)" }} />
        <Legend wrapperStyle={{ color: "#cbd5e1", fontSize: 12 }} />
        {(["Negative", "Neutral", "Positive"] as const).map((k) => (
          <Bar key={k} dataKey={k} stackId="s" fill={SENTIMENT_COLOR[k]} name={`predicted ${k.toLowerCase()}`} />
        ))}
      </BarChart>
    </ResponsiveContainer>
  );
}

export function PriceBandsChart({ bands }: { bands: BatchResponse["price_bands"] }) {
  const data = bands.map((b) => ({ ...b, positive: Math.round(b.positive_share * 100) }));
  return (
    <ResponsiveContainer width="100%" height={240}>
      <BarChart data={data} margin={{ left: -8, right: 8 }}>
        <CartesianGrid vertical={false} stroke="rgba(255,255,255,0.06)" />
        <XAxis dataKey="label" tick={{ ...AXIS, fontSize: 11 }} />
        <YAxis tick={AXIS} domain={[0, 100]} tickFormatter={(v: number) => `${v}%`} />
        <Tooltip contentStyle={TIP} cursor={{ fill: "rgba(255,255,255,0.04)" }}
                 formatter={(v) => [`${v}%`, "positive reviews"]} />
        <Bar dataKey="positive" radius={[6, 6, 0, 0]} fill="#34d399" name="positive reviews" />
      </BarChart>
    </ResponsiveContainer>
  );
}
