import Link from "next/link";

export const metadata = { title: "Offline" };

export default function OfflinePage() {
  return (
    <div className="card mx-auto mt-16 max-w-md space-y-3 text-center">
      <h1 className="text-2xl font-bold">You&apos;re offline</h1>
      <p className="text-slate-400">
        New analyses need the server. Your saved history is still available on the Analyze page.
      </p>
      <Link href="/" className="btn btn-primary">Back to Analyze</Link>
    </div>
  );
}
