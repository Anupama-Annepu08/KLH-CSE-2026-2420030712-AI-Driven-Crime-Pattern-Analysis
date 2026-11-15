import Icon from "./Icon";

export default function Callout({ tone = "info", title, children }) {
  return (
    <div className={`callout callout-${tone}`} role={tone === "warn" ? "note" : undefined}>
      <Icon name={tone === "warn" ? "alert" : "info"} size={18} />
      <div>
        {title && <strong>{title}</strong>}
        <div className="callout-body">{children}</div>
      </div>
    </div>
  );
}
