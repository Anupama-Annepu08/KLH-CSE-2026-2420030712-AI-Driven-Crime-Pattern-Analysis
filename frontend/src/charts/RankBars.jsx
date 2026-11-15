import { fmtInt, fmtPct } from "../lib/format";

// Horizontal ranked bars (HTML/CSS, fully responsive). Optionally clickable (cross-filtering).
export default function RankBars({ items, onToggle, activeKeys = [], total, valueFormat = fmtInt, showShare = true, maxHeight, emptyText = "No data." }) {
  if (!items.length) return <p className="muted">{emptyText}</p>;
  const max = Math.max(1, ...items.map((i) => i.value));
  const clickable = Boolean(onToggle);
  const anyActive = activeKeys.length > 0;
  return (
    <ul className="rank-bars" style={maxHeight ? { maxHeight, overflowY: "auto" } : undefined}>
      {items.map((item) => {
        const active = activeKeys.includes(item.key);
        const content = (
          <>
            <span className="rank-label" title={item.label}>{item.label}</span>
            <span className="rank-track">
              <i style={{ width: `${Math.max(1.5, (item.value / max) * 100)}%`, background: item.color || "var(--accent)", opacity: anyActive && !active ? 0.35 : 1 }} />
            </span>
            <span className="rank-value">
              {valueFormat(item.value)}
              {showShare && total ? <em>{fmtPct(item.value / total, 1)}</em> : item.sub ? <em>{item.sub}</em> : null}
            </span>
          </>
        );
        return (
          <li key={item.key}>
            {clickable ? (
              <button type="button" className={`rank-row ${active ? "active" : ""}`} onClick={() => onToggle(item.key)} aria-pressed={active} title={`Filter to ${item.label}`}>
                {content}
              </button>
            ) : (
              <div className="rank-row">{content}</div>
            )}
          </li>
        );
      })}
    </ul>
  );
}
