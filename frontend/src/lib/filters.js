// Shared filter definitions (kept out of the provider so that file only exports a component).
export const TIME_PRESETS = [
  { id: "any", label: "Any time", from: null, to: null },
  { id: "overnight", label: "Overnight · 00–06", from: 0, to: 6 },
  { id: "morning", label: "Morning · 06–12", from: 6, to: 12 },
  { id: "afternoon", label: "Afternoon · 12–18", from: 12, to: 18 },
  { id: "evening", label: "Evening · 18–24", from: 18, to: 24 },
  { id: "night", label: "Night · 18–06", from: 18, to: 6 },
];

export const RANGE_PRESETS = [
  { id: "all", label: "All data", days: null },
  { id: "30", label: "30 days", days: 30 },
  { id: "14", label: "14 days", days: 14 },
  { id: "7", label: "7 days", days: 7 },
];

export const INITIAL_FILTERS = { start: "", end: "", categories: [], district: "", arrest: "", timeOfDay: "any" };
