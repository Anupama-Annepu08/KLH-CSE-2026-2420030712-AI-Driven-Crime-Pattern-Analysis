import { useCallback, useEffect, useState } from "react";
import { getJson } from "../lib/api";
import { markSync } from "../lib/syncStore";

// Fetches `path` with `params`; re-fetches when they change, cancels stale requests,
// and keeps the previous data on screen while a new request is in flight.
// `loading` is derived (no state is set synchronously inside the effect).
export function useApi(path, params, { enabled = true } = {}) {
  const [tick, setTick] = useState(0);
  const requestKey = `${JSON.stringify([path, params ?? null])}#${tick}`;
  const [result, setResult] = useState({ key: null, data: null, error: null });

  useEffect(() => {
    if (!enabled) return undefined;
    const controller = new AbortController();
    const [requestPath, requestParams] = JSON.parse(requestKey.slice(0, requestKey.lastIndexOf("#")));
    getJson(requestPath, requestParams ?? undefined, { signal: controller.signal })
      .then((data) => {
        markSync();
        setResult({ key: requestKey, data, error: null });
      })
      .catch((error) => {
        if (error.name === "AbortError") return;
        setResult((prev) => ({ key: requestKey, data: prev.data, error }));
      });
    return () => controller.abort();
  }, [requestKey, enabled]);

  const reload = useCallback(() => setTick((t) => t + 1), []);
  const settled = result.key === requestKey;
  return {
    data: result.data,
    loading: enabled && !settled,
    error: settled ? result.error : null,
    reload,
  };
}
