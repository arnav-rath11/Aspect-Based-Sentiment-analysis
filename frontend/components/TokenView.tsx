import type { ExplainClause, TokenRoleName } from "@/lib/types";

const STYLE: Record<TokenRoleName, string> = {
  plain: "text-slate-300",
  cue: "bg-amber-400/20 text-amber-200 ring-1 ring-amber-400/40",
  pos: "bg-emerald-500/15 text-emerald-300",
  neg: "bg-red-500/15 text-red-300",
  flip_pos: "bg-violet-500/20 text-violet-200 ring-1 ring-violet-400/40",
  flip_neg: "bg-sky-500/20 text-sky-200 ring-1 ring-sky-400/40",
};

export const LEGEND: [TokenRoleName, string][] = [
  ["cue", "negation cue"],
  ["flip_neg", "negative word flipped to positive"],
  ["flip_pos", "positive word flipped to negative"],
  ["pos", "positive"],
  ["neg", "negative"],
];

export default function TokenView({ clauses }: { clauses: ExplainClause[] }) {
  return (
    <div className="space-y-3">
      {clauses.map((c, i) => (
        <p key={i} className="flex flex-wrap gap-1.5 font-mono text-sm leading-7">
          {c.tokens.map((tok, j) => (
            <span key={j} className={`rounded-md px-1.5 ${STYLE[tok.r]}`}>{tok.t}</span>
          ))}
        </p>
      ))}
      <ul className="flex flex-wrap gap-x-4 gap-y-1 pt-1 text-xs text-slate-400">
        {LEGEND.map(([role, text]) => (
          <li key={role} className="flex items-center gap-1.5">
            <span className={`inline-block h-3 w-3 rounded ${STYLE[role]}`} /> {text}
          </li>
        ))}
      </ul>
    </div>
  );
}
