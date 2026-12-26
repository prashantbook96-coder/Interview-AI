"use client";

import { useEffect, useState } from "react";
import { useRouter } from "next/navigation";
import {
  SessionViewSchema,
  resolveSessionLifecycle,
  type SessionView,
} from "@/lib/session";

const BACKOFF_MS = [750, 1000, 1500, 2000] as const;

export function shouldStopScoringPoll(view: SessionView): boolean {
  if (view.status === "prep") return false;
  const lifecycle = resolveSessionLifecycle(view);
  if (lifecycle.report_available) return true;
  return (
    lifecycle.scoring_status !== "pending" &&
    lifecycle.scoring_status !== "in_progress"
  );
}

/**
 * Lightweight bounded JSON poller for in-flight prep/scoring sessions.
 * Polls `/api/session/[id]` with bounded backoff and calls `router.refresh()`
 * once when the session reaches a terminal state or a persisted report is ready.
 */
export function ScoringPoll({
  sessionId,
  intervalMs = 750,
  stopAfterMs = 120_000,
  stalledMessage,
}: {
  sessionId?: string;
  intervalMs?: number;
  stopAfterMs?: number;
  stalledMessage?: string;
}) {
  const router = useRouter();
  const [stalled, setStalled] = useState(false);

  useEffect(() => {
    if (stalled) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout> | undefined;
    let attempt = 0;

    const deadline = setTimeout(() => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      setStalled(true);
    }, stopAfterMs);

    if (!sessionId) {
      const legacyPoll = setInterval(() => router.refresh(), intervalMs);
      return () => {
        clearInterval(legacyPoll);
        clearTimeout(deadline);
      };
    }

    const scheduleNext = () => {
      if (cancelled) return;
      const delay =
        attempt === 0
          ? intervalMs
          : (BACKOFF_MS[Math.min(attempt, BACKOFF_MS.length - 1)] ?? 2000);
      attempt += 1;
      timer = setTimeout(() => {
        void pollOnce();
      }, delay);
    };

    const pollOnce = async () => {
      if (cancelled) return;
      try {
        const res = await fetch(`/api/session/${encodeURIComponent(sessionId)}`, {
          cache: "no-store",
        });
        if (res.ok) {
          const parsed = SessionViewSchema.safeParse(await res.json());
          if (parsed.success && shouldStopScoringPoll(parsed.data)) {
            cancelled = true;
            clearTimeout(deadline);
            router.refresh();
            return;
          }
        }
      } catch {
        // Keep polling until stopAfterMs deadline on transient network blips.
      }
      scheduleNext();
    };

    scheduleNext();

    return () => {
      cancelled = true;
      if (timer) clearTimeout(timer);
      clearTimeout(deadline);
    };
  }, [router, sessionId, intervalMs, stopAfterMs, stalled]);

  if (!stalled || !stalledMessage) return null;
  return (
    <p
      role="status"
      className="mt-2 max-w-sm text-sm leading-relaxed text-muted"
    >
      {stalledMessage}
    </p>
  );
}
