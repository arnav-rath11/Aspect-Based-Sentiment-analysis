import { heat, pct, prettyAspect } from "@/lib/labels";
import type { BatchAspect, GroupSummary } from "@/lib/types";

/** Group x aspect grid coloured by mean aspect score (0-5). */
export default function Heatmap({ groups, aspects, label }: { groups: GroupSummary[]; aspects: BatchAspect[]; label: string }) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full min-w-[34rem] border-separate border-spacing-1 text-sm">
        <thead className="text-xs uppercase text-slate-400">
          <tr>
            <th className="px-2 text-left">{label}</th>
            <th className="px-2">Reviews</th>
            <th className="px-2">Positive</th>
            {aspects.map((a) => <th key={a.aspect} className="px-1 font-medium">{prettyAspect(a.aspect)}</th>)}
          </tr>
        </thead>
        <tbody>
          {groups.map((g) => (
            <tr key={g.name}>
              <td className="max-w-40 truncate px-2 py-1 font-medium" title={g.name}>{g.name}</td>
              <td className="px-2 text-center tabular-nums text-slate-300">{g.reviews}</td>
              <td className="px-2 text-center tabular-nums text-slate-300">{pct(g.positive_share)}</td>
              {aspects.map((a) => {
                const v = g.scores[a.aspect];
                return (
                  <td key={a.aspect} className="rounded-md px-1 py-1.5 text-center tabular-nums"
                      style={{ background: heat(v) }} title={v === undefined ? "not enough mentions" : `${v.toFixed(2)} / 5`}>
                    {v === undefined ? "–" : v.toFixed(1)}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
