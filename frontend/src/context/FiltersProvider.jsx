import { useCallback, useMemo, useState } from "react";
import { FiltersContext } from "./filtersContext";
import { useApi } from "../hooks/useApi";
import { addDays } from "../lib/format";
import { INITIAL_FILTERS, RANGE_PRESETS, TIME_PRESETS } from "../lib/filters";
import { makeCategoryColor } from "../lib/theme";

// Global, shared filters. Every page that shows observed incident data reads from here,
// so changing a filter updates all of its charts, tables and the map from the real API.
export default function FiltersProvider({ children }) {
  const [filters, setFilters] = useState(INITIAL_FILTERS);
  const optionsRequest = useApi("/chicago/filter-options");
  const options = optionsRequest.data;

  const params = useMemo(() => {
    const time = TIME_PRESETS.find((t) => t.id === filters.timeOfDay) || TIME_PRESETS[0];
    return {
      start_date: filters.start || undefined,
      end_date: filters.end || undefined,
      crime_types: filters.categories.length ? filters.categories.join(",") : undefined,
      district: filters.district === "" ? undefined : filters.district,
      arrest: filters.arrest === "" ? undefined : filters.arrest === "yes",
      hour_from: time.from ?? undefined,
      hour_to: time.to ?? undefined,
    };
  }, [filters]);

  const lastComplete = options?.date_range?.last_complete_day?.slice(0, 10) || options?.date_range?.end?.slice(0, 10) || "";
  const dataStart = options?.date_range?.start?.slice(0, 10) || "";

  const colorFor = useMemo(() => makeCategoryColor((options?.categories || []).map((c) => c.category)), [options]);

  const patch = useCallback((change) => setFilters((f) => ({ ...f, ...change })), []);

  const applyRangePreset = useCallback(
    (id) => {
      const preset = RANGE_PRESETS.find((p) => p.id === id);
      if (!preset || preset.days === null || !lastComplete) {
        patch({ start: "", end: "" });
        return;
      }
      patch({ start: addDays(lastComplete, -(preset.days - 1)), end: lastComplete });
    },
    [lastComplete, patch]
  );

  const activeRangePreset = useMemo(() => {
    if (!filters.start && !filters.end) return "all";
    const match = RANGE_PRESETS.find((p) => p.days && lastComplete && filters.end === lastComplete && filters.start === addDays(lastComplete, -(p.days - 1)));
    return match ? match.id : "custom";
  }, [filters.start, filters.end, lastComplete]);

  const toggleCategory = useCallback(
    (name) =>
      setFilters((f) => ({
        ...f,
        categories: f.categories.includes(name) ? f.categories.filter((c) => c !== name) : [...f.categories, name],
      })),
    []
  );

  const reset = useCallback(() => setFilters(INITIAL_FILTERS), []);

  const activeCount =
    (filters.start || filters.end ? 1 : 0) +
    (filters.categories.length ? 1 : 0) +
    (filters.district !== "" ? 1 : 0) +
    (filters.arrest !== "" ? 1 : 0) +
    (filters.timeOfDay !== "any" ? 1 : 0);

  const value = useMemo(
    () => ({
      filters, params, options, optionsRequest, colorFor, lastComplete, dataStart, activeCount,
      activeRangePreset, patch, applyRangePreset, toggleCategory, reset,
    }),
    [filters, params, options, optionsRequest, colorFor, lastComplete, dataStart, activeCount, activeRangePreset, patch, applyRangePreset, toggleCategory, reset]
  );

  return <FiltersContext.Provider value={value}>{children}</FiltersContext.Provider>;
}
