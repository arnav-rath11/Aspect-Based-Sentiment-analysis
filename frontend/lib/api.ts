import type { AnalyzeResponse, BatchResponse } from "./types";

export const API_URL = (process.env.NEXT_PUBLIC_API_URL ?? "http://localhost:8000").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message: string, public status: number) {
    super(message);
  }
}

async function parse<T>(res: Response): Promise<T> {
  if (res.ok) return (await res.json()) as T;
  let detail = `Request failed (${res.status})`;
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") detail = body.detail;
    else if (Array.isArray(body?.detail)) detail = body.detail.map((d: { msg: string }) => d.msg).join("; ");
  } catch {
    /* non-JSON error body */
  }
  throw new ApiError(detail, res.status);
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  try {
    return await parse<T>(await fetch(`${API_URL}${path}`, init));
  } catch (err) {
    if (err instanceof ApiError) throw err;
    throw new ApiError("Cannot reach the analysis server. Check your connection or that the API is running.", 0);
  }
}

export function analyze(review: string, opts: { useImplicit: boolean; compare: boolean }) {
  return request<AnalyzeResponse>("/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ review, use_implicit: opts.useImplicit, compare: opts.compare }),
  });
}

export interface BatchParams {
  column: string;
  product: string;
  brand: string;
  rating: string;
  price: string;
  votes: string;
  maxRows: number;
  useImplicit: boolean;
}

export function analyzeBatch(file: File, p: BatchParams) {
  const form = new FormData();
  form.append("file", file);
  form.append("column", p.column);
  const optional: [string, string][] = [
    ["product_col", p.product], ["brand_col", p.brand], ["rating_col", p.rating],
    ["price_col", p.price], ["votes_col", p.votes],
  ];
  for (const [key, value] of optional) if (value) form.append(key, value);
  form.append("max_rows", String(p.maxRows));
  form.append("use_implicit", String(p.useImplicit));
  return request<BatchResponse>("/batch", { method: "POST", body: form });
}

export async function checkHealth(): Promise<boolean> {
  try {
    const res = await fetch(`${API_URL}/health`, { cache: "no-store" });
    return res.ok && (await res.json()).models_loaded === true;
  } catch {
    return false;
  }
}
