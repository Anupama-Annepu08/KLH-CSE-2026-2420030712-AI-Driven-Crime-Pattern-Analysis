import Icon from "./Icon";
import Sparkline from "./Sparkline";
import { fmtSigned } from "../lib/format";

// `delta` is a percentage change (or null when it can't be computed from the data).
// For crime counts, an increase is shown in the accent colour and a decrease in green.
export default function KpiCard({ label, value, sub, delta, deltaLabel, spark, icon = "analysis", tone = "accent", loading, caution, neutralDelta }) {
  const direction = delta === null || delta === undefined ? "none" : delta > 0.05 ? "up" : delta < -0.05 ? "down" : "flat";
  const sparkColor = tone === "ok" ? "#3fb68b" : tone === "blue" ? "#5b9bd5" : tone === "warn" ? "#e3a63a" : "#e8743b";
  return (
    <article className={`kpi kpi-${tone} ${caution ? "kpi-caution" : ""}`}>
      <div className="kpi-top">
        <span className="kpi-icon"><Icon name={icon} size={17} /></span>
        <span className="kpi-label">{label}</span>
      </div>
      <div className="kpi-main">
        <strong className="kpi-value">{loading ? "…" : value}</strong>
        {spark && <div className="kpi-spark"><Sparkline values={spark} color={sparkColor} /></div>}
      </div>
      <div className="kpi-foot">
        {direction !== "none" && (
          <span className={`delta delta-${neutralDelta ? "neutral" : direction}`}>
            <Icon name={direction === "up" ? "up" : direction === "down" ? "down" : "flat"} size={13} strokeWidth={2.2} />
            {fmtSigned(delta)}
          </span>
        )}
        <span className="kpi-sub">{deltaLabel && direction !== "none" ? deltaLabel : sub}</span>
      </div>
    </article>
  );
}
