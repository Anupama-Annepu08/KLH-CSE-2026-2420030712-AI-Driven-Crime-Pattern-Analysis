import Icon from "./Icon";

export function LoadingBlock({ label = "Loading from the GARUDA API…", height = 160 }) {
  return (
    <div className="state state-loading" style={{ minHeight: height }} role="status" aria-live="polite">
      <span className="spinner" aria-hidden="true" />
      <span>{label}</span>
    </div>
  );
}

export function ErrorState({ error, onRetry, height = 160 }) {
  return (
    <div className="state state-error" style={{ minHeight: height }} role="alert">
      <Icon name="alert" size={22} />
      <strong>Couldn’t load this data</strong>
      <span>{error?.message || "Unknown error"}</span>
      {onRetry && (
        <button type="button" className="btn btn-ghost" onClick={onRetry}>
          <Icon name="refresh" size={15} /> Try again
        </button>
      )}
    </div>
  );
}

export function EmptyState({ message = "No records match the current filters.", hint, height = 160 }) {
  return (
    <div className="state state-empty" style={{ minHeight: height }}>
      <Icon name="info" size={22} />
      <strong>{message}</strong>
      {hint && <span>{hint}</span>}
    </div>
  );
}
