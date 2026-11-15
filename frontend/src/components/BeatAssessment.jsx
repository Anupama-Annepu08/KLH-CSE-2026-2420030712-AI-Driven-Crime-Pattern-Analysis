import Callout from "./Callout";
import Icon from "./Icon";
import { LoadingBlock } from "./States";
import { RISK_COLORS } from "../lib/theme";
import { fmtDate, fmtInt, fmtNum, fmtPct, titleCase } from "../lib/format";

function SignalBar({ label, value, hint }) {
  const pct = Math.max(0, Math.min(100, Math.round(Number(value) * 100)));
  return (
    <div className="signal">
      <div className="signal-head"><span>{label}</span><strong>{pct}%</strong></div>
      <div className="signal-track"><i style={{ width: `${pct}%` }} /></div>
      {hint && <small>{hint}</small>}
    </div>
  );
}

function SignalFlag({ label, on, onText, offText, hint }) {
  return (
    <div className="signal">
      <div className="signal-head"><span>{label}</span><strong className={on ? "text-accent" : ""}>{on ? onText : offText}</strong></div>
      {hint && <small>{hint}</small>}
    </div>
  );
}

// On-demand model estimate for one beat. Observed counts and model output are kept in separate blocks.
export default function BeatAssessment({ beat, info, stats, statsLoading, assessment, loading, error, onRun, onClose, evaluation }) {
  const result = assessment?.result;
  const level = result?.consensus?.risk_level;
  const e4 = evaluation?.ablation_summary?.find((r) => String(r.Experiment).startsWith("E4"));
  const weights = evaluation?.protocol?.weights;

  return (
    <section className="panel assessment">
      <header className="panel-head">
        <div>
          <h3>Beat {beat}</h3>
          <p>{info?.district ? `District ${info.district}` : "Selected beat"}</p>
        </div>
        <div className="panel-actions"><button type="button" className="icon-btn" onClick={onClose} aria-label="Close beat details"><Icon name="close" size={16} /></button></div>
      </header>
      <div className="panel-body">
        <div className="block">
          <span className="block-tag tag-obs">Observed · historical records</span>
          {statsLoading && !stats ? <LoadingBlock height={70} label="Loading beat records…" /> : (
            <dl className="stat-list">
              <div><dt>Incidents (current filters)</dt><dd>{fmtInt(stats?.totals?.records)}</dd></div>
              <div><dt>Most common</dt><dd>{stats?.categories?.[0] ? titleCase(stats.categories[0].category) : "—"}</dd></div>
              <div><dt>Arrest rate</dt><dd>{stats?.totals?.records ? fmtPct(stats.totals.arrest_rate) : "—"}</dd></div>
              <div><dt>Violent share</dt><dd>{stats?.totals?.records ? fmtPct(stats.totals.violent_share) : "—"}</dd></div>
            </dl>
          )}
        </div>

        <div className="block">
          <span className="block-tag tag-model">Model estimate · on demand</span>
          {!result && !loading && (
            <>
              <p className="muted small">Runs the GARUDA consensus pipeline (XGBoost, temporal, anomaly and spatial signals) for this beat using its most recent observed activity.</p>
              <button type="button" className="btn btn-primary btn-block" onClick={onRun} disabled={!info || info.latitude === null}>
                <Icon name="target" size={16} /> Run risk assessment
              </button>
              {info && info.latitude === null && <p className="muted small">This beat has no recorded coordinates, so it can’t be assessed.</p>}
            </>
          )}
          {loading && <LoadingBlock height={90} label="Cross-checking signals…" />}
          {error && <div className="inline-error" role="alert">{error}</div>}
          {result && (
            <div className="signals">
              <div className="consensus">
                <div>
                  <span>Consensus score</span>
                  <strong>{Math.round(result.consensus.consensus_score * 100)}%</strong>
                </div>
                <span className="risk-pill" style={{ "--risk": RISK_COLORS[level] }}>{level} model risk</span>
              </div>
              <SignalBar label="ML probability" value={result.signals.ml_probability} />
              <SignalBar label="Temporal consistency" value={result.signals.temporal_consistency} />
              <SignalFlag label="Anomaly detector" on={result.signals.anomaly_signal === 1} onText="Flagged" offText="Not flagged" hint={`Isolation Forest score ${fmtNum(result.signals.anomaly_score, 3)}`} />
              <SignalFlag label="Spatial check" on={result.signals.spatial_signal === 1} onText="In dense area" offText="Outside dense area" hint="DBSCAN core-sample proximity" />
              <details className="inputs">
                <summary>Inputs sent to the model</summary>
                <dl className="stat-list">
                  <div><dt>Anchor date (beat’s latest record)</dt><dd>{fmtDate(assessment.anchorDate)}</dd></div>
                  <div><dt>Incidents that day</dt><dd>{fmtInt(assessment.input.daily_crime_count)}</dd></div>
                  <div><dt>Violent that day</dt><dd>{fmtInt(assessment.input.violent_crime_count)}</dd></div>
                  <div><dt>Last 7 days</dt><dd>{fmtInt(assessment.input.crime_count_7d)}</dd></div>
                  <div><dt>Last 30 days</dt><dd>{fmtInt(assessment.input.crime_count_30d)}</dd></div>
                </dl>
                {weights && <p className="muted small">Consensus weights: ML {weights.ml * 100}% · temporal {weights.temporal * 100}% · anomaly {weights.anomaly * 100}% · spatial {weights.spatial * 100}%.</p>}
              </details>
              <button type="button" className="btn btn-ghost btn-block" onClick={onRun}><Icon name="refresh" size={14} /> Re-run</button>
            </div>
          )}
        </div>

        <Callout tone="warn" title="Read with care">
          Model estimates are exploratory.{" "}
          {e4 ? <>The deployed configuration scored ROC-AUC {fmtNum(e4["ROC-AUC Mean"], 3)} on held-out dates (0.50 is chance). </> : null}
          The estimate describes this beat’s recent pattern, not a prediction that a crime will occur.
        </Callout>
      </div>
    </section>
  );
}
