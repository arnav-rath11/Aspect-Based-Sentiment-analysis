"use client";

import { useCallback, useEffect, useState } from "react";
import type { AnalyzeResponse, HistoryItem } from "./types";

const KEY = "absa.history.v1";
const MAX_ITEMS = 40;

function read(): HistoryItem[] {
  try {
    const raw = window.localStorage.getItem(KEY);
    return raw ? (JSON.parse(raw) as HistoryItem[]) : [];
  } catch {
    return [];
  }
}

function write(items: HistoryItem[]) {
  try {
    window.localStorage.setItem(KEY, JSON.stringify(items));
  } catch {
    /* storage full or blocked: history is a convenience, not critical */
  }
}

/** Analysis history kept on the device, so past results stay readable offline. */
export function useHistory() {
  const [items, setItems] = useState<HistoryItem[]>([]);

  useEffect(() => setItems(read()), []);

  const add = useCallback((review: string, result: AnalyzeResponse) => {
    const next = [{ id: crypto.randomUUID(), ts: Date.now(), review, result }, ...read()].slice(0, MAX_ITEMS);
    write(next);
    setItems(next);
  }, []);

  const remove = useCallback((id: string) => {
    const next = read().filter((i) => i.id !== id);
    write(next);
    setItems(next);
  }, []);

  const clear = useCallback(() => {
    write([]);
    setItems([]);
  }, []);

  return { items, add, remove, clear };
}
