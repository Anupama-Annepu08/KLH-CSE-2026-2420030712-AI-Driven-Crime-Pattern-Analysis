import { EmptyState, ErrorState, LoadingBlock } from "./States";

// Standard card. Pass `request` (the object returned by useApi) to get loading / error handling for free.
export default function Panel({
  title, subtitle, actions, footer, children, request, empty, emptyMessage, className = "", bodyClassName = "", minHeight = 120,
}) {
  const hasData = Boolean(request?.data);
  let body;
  if (request?.error && !hasData) body = <ErrorState error={request.error} onRetry={request.reload} height={minHeight} />;
  else if (request?.loading && !hasData) body = <LoadingBlock height={minHeight} />;
  else if (empty) body = <EmptyState message={emptyMessage} height={minHeight} />;
  else body = children;

  return (
    <section className={`panel ${className}`} aria-busy={request?.loading ? "true" : "false"}>
      {request?.loading && hasData && <div className="panel-progress" aria-hidden="true" />}
      {(title || actions) && (
        <header className="panel-head">
          <div>
            {title && <h3>{title}</h3>}
            {subtitle && <p>{subtitle}</p>}
          </div>
          {actions && <div className="panel-actions">{actions}</div>}
        </header>
      )}
      {request?.error && hasData && (
        <div className="inline-error" role="alert">
          Showing the last loaded data — refresh failed: {request.error.message}
        </div>
      )}
      <div className={`panel-body ${bodyClassName}`}>{body}</div>
      {footer && <footer className="panel-foot">{footer}</footer>}
    </section>
  );
}
