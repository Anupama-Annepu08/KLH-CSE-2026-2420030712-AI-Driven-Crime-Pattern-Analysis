// Chart colours (recharts needs literal values). Keep in sync with index.css tokens.
export const COLORS = {
  accent: "#e8743b",
  accentSoft: "#f39a63",
  blue: "#5b9bd5",
  teal: "#3fb7a3",
  purple: "#8b7bd8",
  amber: "#d9a441",
  pink: "#d86f9a",
  slate: "#7c8aa5",
  ok: "#3fb68b",
  warn: "#e3a63a",
  danger: "#ef5350",
  grid: "#1f2a3d",
  axis: "#6f7b93",
  text: "#a7b1c6",
};

// Stable colour per crime category (top categories get distinct hues, the rest share a muted tone).
const CATEGORY_PALETTE = [COLORS.accent, COLORS.blue, COLORS.teal, COLORS.purple, COLORS.amber, COLORS.pink, "#6fc0e8", "#9bcf6b"];

export function makeCategoryColor(orderedCategories = []) {
  const map = new Map();
  orderedCategories.forEach((name, index) => {
    map.set(name, index < CATEGORY_PALETTE.length ? CATEGORY_PALETTE[index] : COLORS.slate);
  });
  return (name) => map.get(name) || COLORS.slate;
}

export const RISK_COLORS = { LOW: COLORS.ok, MEDIUM: COLORS.warn, HIGH: COLORS.danger };

// Observed-density heat ramp (low → high). Used by the map layer and its legend.
export const HEAT_GRADIENT = { 0.15: "#2b6cb0", 0.4: "#3fb7a3", 0.62: "#e3a63a", 0.82: "#e8743b", 1.0: "#f2603a" };
