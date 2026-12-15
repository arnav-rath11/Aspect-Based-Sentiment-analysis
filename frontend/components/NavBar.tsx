"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { checkHealth } from "@/lib/api";

const LINKS = [
  { href: "/", label: "Analyze" },
  { href: "/batch", label: "Dataset" },
];

type Status = "checking" | "ready" | "down" | "offline";

export default function NavBar() {
  const path = usePathname();
  const [status, setStatus] = useState<Status>("checking");

  useEffect(() => {
    let alive = true;
    const run = async () => {
      if (!navigator.onLine) return alive && setStatus("offline");
      const ok = await checkHealth();
      if (alive) setStatus(ok ? "ready" : "down");
    };
    run();
    const onChange = () => run();
    window.addEventListener("online", onChange);
    window.addEventListener("offline", onChange);
    const timer = window.setInterval(run, 60_000);
    return () => {
      alive = false;
      window.removeEventListener("online", onChange);
      window.removeEventListener("offline", onChange);
      window.clearInterval(timer);
    };
  }, []);

  const dot = { checking: "bg-slate-500", ready: "bg-emerald-400", down: "bg-red-400", offline: "bg-amber-400" }[status];
  const text = { checking: "Checking…", ready: "API ready", down: "API unreachable", offline: "Offline" }[status];

  return (
    <header className="sticky top-0 z-20 border-b border-white/10 bg-slate-950/80 backdrop-blur">
      <div className="mx-auto flex max-w-6xl items-center justify-between gap-4 px-4 py-3 sm:px-6">
        <Link href="/" className="flex items-center gap-2 font-semibold tracking-tight">
          <span className="grid h-8 w-8 place-items-center rounded-lg bg-gradient-to-br from-sky-500 to-violet-500 text-sm font-bold">A</span>
          <span>ABSA Studio</span>
        </Link>
        <nav className="flex items-center gap-1">
          {LINKS.map((l) => (
            <Link
              key={l.href}
              href={l.href}
              className={`rounded-lg px-3 py-1.5 text-sm transition ${
                path === l.href ? "bg-white/10 text-white" : "text-slate-400 hover:text-white"
              }`}
            >
              {l.label}
            </Link>
          ))}
        </nav>
        <span className="hidden items-center gap-2 text-xs text-slate-400 sm:flex" role="status">
          <span className={`h-2 w-2 rounded-full ${dot}`} />
          {text}
        </span>
      </div>
    </header>
  );
}
