import { useMemo, useState } from "react";
import Icon from "./Icon";

// Sortable, searchable table. Columns: { key, label, align, render(row), sortValue(row), searchValue(row) }.
export default function DataTable({ columns, rows, defaultSort, searchable = false, searchPlaceholder = "Search", pageSize = 10, onRowClick, rowKey, selectedKey, emptyText = "No rows to show.", caption, dense }) {
  const [sort, setSort] = useState(defaultSort || null);
  const [query, setQuery] = useState("");
  const [shown, setShown] = useState(pageSize);

  const processed = useMemo(() => {
    let list = rows || [];
    const q = query.trim().toLowerCase();
    if (q) {
      list = list.filter((row) =>
        columns.some((c) => String(c.searchValue ? c.searchValue(row) : row[c.key] ?? "").toLowerCase().includes(q))
      );
    }
    if (sort) {
      const col = columns.find((c) => c.key === sort.key);
      if (col) {
        const val = (row) => (col.sortValue ? col.sortValue(row) : row[col.key]);
        list = [...list].sort((a, b) => {
          const av = val(a); const bv = val(b);
          if (av === bv) return 0;
          if (av === null || av === undefined) return 1;
          if (bv === null || bv === undefined) return -1;
          const cmp = typeof av === "number" && typeof bv === "number" ? av - bv : String(av).localeCompare(String(bv));
          return sort.dir === "asc" ? cmp : -cmp;
        });
      }
    }
    return list;
  }, [rows, columns, query, sort]);

  const toggleSort = (key) => setSort((s) => (s && s.key === key ? { key, dir: s.dir === "asc" ? "desc" : "asc" } : { key, dir: "desc" }));
  const visible = processed.slice(0, shown);

  return (
    <div className="table-wrap">
      {searchable && (
        <div className="table-tools">
          <label className="search-box">
            <Icon name="search" size={15} />
            <input type="search" placeholder={searchPlaceholder} value={query} onChange={(e) => { setQuery(e.target.value); setShown(pageSize); }} aria-label={searchPlaceholder} />
          </label>
          <span className="table-count">{processed.length.toLocaleString()} row{processed.length === 1 ? "" : "s"}</span>
        </div>
      )}
      <div className="table-scroll">
        <table className={`data-table ${dense ? "dense" : ""}`}>
          {caption && <caption className="sr-only">{caption}</caption>}
          <thead>
            <tr>
              {columns.map((c) => {
                const active = sort && sort.key === c.key;
                return (
                  <th key={c.key} scope="col" style={{ textAlign: c.align || "left", width: c.width }} aria-sort={active ? (sort.dir === "asc" ? "ascending" : "descending") : "none"}>
                    <button type="button" className="th-sort" onClick={() => toggleSort(c.key)}>
                      {c.label}
                      <span className={`sort-caret ${active ? "on" : ""}`}>{active ? (sort.dir === "asc" ? "▲" : "▼") : "↕"}</span>
                    </button>
                  </th>
                );
              })}
            </tr>
          </thead>
          <tbody>
            {visible.map((row, i) => {
              const key = rowKey ? rowKey(row) : i;
              const clickable = Boolean(onRowClick);
              return (
                <tr
                  key={key}
                  className={`${clickable ? "clickable" : ""} ${selectedKey !== undefined && selectedKey === key ? "selected" : ""}`}
                  onClick={clickable ? () => onRowClick(row) : undefined}
                  onKeyDown={clickable ? (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); onRowClick(row); } } : undefined}
                  tabIndex={clickable ? 0 : undefined}
                >
                  {columns.map((c) => (
                    <td key={c.key} style={{ textAlign: c.align || "left" }}>{c.render ? c.render(row) : row[c.key] ?? "—"}</td>
                  ))}
                </tr>
              );
            })}
            {!visible.length && (
              <tr><td colSpan={columns.length} className="table-empty">{emptyText}</td></tr>
            )}
          </tbody>
        </table>
      </div>
      {processed.length > shown && (
        <button type="button" className="btn btn-ghost table-more" onClick={() => setShown((s) => s + pageSize)}>
          Show {Math.min(pageSize, processed.length - shown)} more
        </button>
      )}
    </div>
  );
}
