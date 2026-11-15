import { useEffect, useMemo, useRef, useState } from "react";
import Icon from "./Icon";
import { useFilters } from "../hooks/useFilters";
import { RANGE_PRESETS, TIME_PRESETS } from "../lib/filters";
import { fmtInt, titleCase } from "../lib/format";

function CategoryPicker() {
  const { filters, options, toggleCategory, patch, colorFor } = useFilters();
  const [open, setOpen] = useState(false);
  const [query, setQuery] = useState("");
  const rootRef = useRef(null);

  useEffect(() => {
    if (!open) return undefined;
    const onDown = (e) => { if (rootRef.current && !rootRef.current.contains(e.target)) setOpen(false); };
    const onKey = (e) => { if (e.key === "Escape") setOpen(false); };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => { document.removeEventListener("mousedown", onDown); document.removeEventListener("keydown", onKey); };
  }, [open]);

  const categories = useMemo(() => {
    const list = options?.categories || [];
    const q = query.trim().toLowerCase();
    return q ? list.filter((c) => c.category.toLowerCase().includes(q)) : list;
  }, [options, query]);

  const count = filters.categories.length;
  const label = count === 0 ? "All categories" : count === 1 ? titleCase(filters.categories[0]) : `${count} categories`;

  return (
    <div className="field category-picker" ref={rootRef}>
      <span className="field-label">Crime category</span>
      <button type="button" className="select-like" aria-haspopup="listbox" aria-expanded={open} onClick={() => setOpen((o) => !o)}>
        <span>{label}</span>
        <Icon name="chevron" size={15} />
      </button>
      {open && (
        <div className="popover" role="listbox" aria-multiselectable="true" aria-label="Crime categories">
          <input
            className="popover-search"
            type="search"
            placeholder="Search categories"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            autoFocus
            aria-label="Search categories"
          />
          <div className="popover-list">
            {categories.map((c) => (
              <label key={c.category} className="check-row">
                <input type="checkbox" checked={filters.categories.includes(c.category)} onChange={() => toggleCategory(c.category)} />
                <i className="swatch" style={{ background: colorFor(c.category) }} />
                <span>{titleCase(c.category)}</span>
                <em>{fmtInt(c.count)}</em>
              </label>
            ))}
            {!categories.length && <div className="popover-empty">No categories match “{query}”.</div>}
          </div>
          <div className="popover-foot">
            <button type="button" className="btn btn-ghost" onClick={() => patch({ categories: [] })} disabled={!count}>Clear</button>
            <button type="button" className="btn btn-primary" onClick={() => setOpen(false)}>Done</button>
          </div>
        </div>
      )}
    </div>
  );
}

// layout="bar" for page toolbars, layout="stack" for the Hotspot Map side panel.
export default function Filters({ layout = "bar", show = {} }) {
  const { filters, options, patch, applyRangePreset, activeRangePreset, reset, activeCount, dataStart, lastComplete } = useFilters();
  const visible = { range: true, category: true, district: true, arrest: true, time: true, ...show };
  const dataEnd = options?.date_range?.end?.slice(0, 10) || "";

  return (
    <div className={`filters filters-${layout}`} role="search" aria-label="Data filters">
      {visible.range && (
        <div className="field field-range">
          <span className="field-label">Date range</span>
          <div className="range-inputs">
            <input type="date" aria-label="Start date" value={filters.start} min={dataStart} max={filters.end || dataEnd} onChange={(e) => patch({ start: e.target.value })} />
            <span className="range-sep">→</span>
            <input type="date" aria-label="End date" value={filters.end} min={filters.start || dataStart} max={dataEnd} onChange={(e) => patch({ end: e.target.value })} />
          </div>
          <div className="chips" role="group" aria-label="Date range presets">
            {RANGE_PRESETS.map((p) => (
              <button key={p.id} type="button" className={`chip ${activeRangePreset === p.id ? "active" : ""}`} aria-pressed={activeRangePreset === p.id} onClick={() => applyRangePreset(p.id)} disabled={p.days !== null && !lastComplete}>
                {p.label}
              </button>
            ))}
          </div>
        </div>
      )}
      {visible.category && <CategoryPicker />}
      {visible.district && (
        <label className="field">
          <span className="field-label">District</span>
          <select value={filters.district} onChange={(e) => patch({ district: e.target.value === "" ? "" : Number(e.target.value) })}>
            <option value="">All districts</option>
            {(options?.districts || []).map((d) => (
              <option key={d.district} value={d.district}>District {d.district} · {fmtInt(d.count)}</option>
            ))}
          </select>
        </label>
      )}
      {visible.time && (
        <label className="field">
          <span className="field-label">Time of day</span>
          <select value={filters.timeOfDay} onChange={(e) => patch({ timeOfDay: e.target.value })}>
            {TIME_PRESETS.map((t) => <option key={t.id} value={t.id}>{t.label}</option>)}
          </select>
        </label>
      )}
      {visible.arrest && (
        <label className="field">
          <span className="field-label">Arrest</span>
          <select value={filters.arrest} onChange={(e) => patch({ arrest: e.target.value })}>
            <option value="">Any</option>
            <option value="yes">Arrest made</option>
            <option value="no">No arrest</option>
          </select>
        </label>
      )}
      <div className="field field-reset">
        <button type="button" className="btn btn-ghost" onClick={reset} disabled={!activeCount}>
          <Icon name="close" size={14} /> Reset{activeCount ? ` (${activeCount})` : ""}
        </button>
      </div>
    </div>
  );
}
