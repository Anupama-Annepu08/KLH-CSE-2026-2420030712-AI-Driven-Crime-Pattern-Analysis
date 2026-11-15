import { useApi } from "./useApi";
import { useFilters } from "./useFilters";

// One consistent aggregate (totals, categories, series, hours, weekdays, beats, anomalies)
// for the current global filters. `extra` lets a page add e.g. a single beat.
export function useExplore({ granularity = "daily", topN = 5, extra, enabled = true } = {}) {
  const { params } = useFilters();
  return useApi("/chicago/explore", { ...params, ...extra, granularity, top_n: topN }, { enabled });
}
