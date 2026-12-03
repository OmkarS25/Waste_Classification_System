"use client";

import { useCallback, useEffect, useState } from "react";

export type RecentPrediction = {
  id: string;
  label: string;
  confidence: number;
  timestamp: number;
  thumbnail?: string;
  source: "api" | "demo";
};

const STORAGE_KEY = "ecolens:recent-predictions";
const LIMIT = 6;

export function useRecentPredictions() {
  const [items, setItems] = useState<RecentPrediction[]>([]);

  useEffect(() => {
    try {
      const raw = window.localStorage.getItem(STORAGE_KEY);
      if (!raw) return;
      const parsed = JSON.parse(raw) as RecentPrediction[];
      // localStorage is an external system; hydrate the list once on mount.
      // eslint-disable-next-line react-hooks/set-state-in-effect
      if (Array.isArray(parsed)) setItems(parsed.slice(0, LIMIT));
    } catch {
      // Corrupt storage is not worth breaking the page over.
    }
  }, []);

  const persist = useCallback((next: RecentPrediction[]) => {
    setItems(next);
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
    } catch {
      // Storage can be full or disabled; the in-memory list still works.
    }
  }, []);

  const add = useCallback(
    (entry: Omit<RecentPrediction, "timestamp">) => {
      setItems((current) => {
        const next = [
          { ...entry, timestamp: Date.now() },
          ...current.filter((item) => item.id !== entry.id),
        ].slice(0, LIMIT);
        try {
          window.localStorage.setItem(STORAGE_KEY, JSON.stringify(next));
        } catch {
          // Ignore quota errors.
        }
        return next;
      });
    },
    [],
  );

  const clear = useCallback(() => persist([]), [persist]);

  return { items, add, clear };
}
