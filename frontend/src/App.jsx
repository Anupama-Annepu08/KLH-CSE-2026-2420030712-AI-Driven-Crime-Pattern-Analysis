import { Suspense, lazy, useCallback, useEffect, useMemo, useState, useSyncExternalStore } from "react";
import FiltersProvider from "./context/FiltersProvider";
import { useFilters } from "./hooks/useFilters";
import Icon from "./components/Icon";
import { LoadingBlock } from "./components/States";
import { getJson } from "./lib/api";
import { normalizeBeat } from "./lib/format";
import { getLastSync, subscribeSync } from "./lib/syncStore";
const OverviewPage = lazy(() => import("./pages/OverviewPage"));
const HotspotMapPage = lazy(() => import("./pages/HotspotMapPage"));
const CrimeAnalysisPage = lazy(() => import("./pages/CrimeAnalysisPage"));
const TemporalPage = lazy(() => import("./pages/TemporalPage"));
const ModelEvaluationPage = lazy(() => import("./pages/ModelEvaluationPage"));
const DatasetsPage = lazy(() => import("./pages/DatasetsPage"));
const ResearchPage = lazy(() => import("./pages/ResearchPage"));
import "./App.css";
import "./pages.css";

const PAGES = [
  { id: "overview", label: "Overview", icon: "overview", group: "Intelligence" },
  { id: "map", label: "Hotspot Map", icon: "map", group: "Intelligence" },
  { id: "analysis", label: "Crime Analysis", icon: "analysis", group: "Intelligence" },
  { id: "temporal", label: "Temporal Analysis", icon: "clock", group: "Intelligence" },
  { id: "model", label: "Model Evaluation", icon: "model", group: "Model & data" },
  { id: "datasets", label: "Datasets & Quality", icon: "database", group: "Model & data" },
  { id: "research", label: "Research & About", icon: "book", group: "About" },
];

function readHash() {
  const id = window.location.hash.replace(/^#\/?/, "");
  return PAGES.some((p) => p.id === id) ? id : "overview";
}

function useHashPage() {
  const [page, setPage] = useState(readHash);
  useEffect(() => {
    const onChange = () => setPage(readHash());
    window.addEventListener("hashchange", onChange);
    return () => window.removeEventListener("hashchange", onChange);
  }, []);
  const navigate = useCallback((id) => {
    window.location.hash = `/${id}`;
    setPage(id);
  }, []);
  return [page, navigate];
}

function useApiHealth(refreshKey) {
  const [state, setState] = useState({ status: "checking", error: "" });
  useEffect(() => {
    let cancelled = false;
    const check = async () => {
      try {
        const health = await getJson("/health");
        if (!cancelled) setState({ status: health.status === "healthy" ? "online" : "degraded", error: "" });
      } catch (error) {
        if (!cancelled) setState({ status: "offline", error: error.message });
      }
    };
    check();
    const timer = window.setInterval(check, 30000);
    return () => { cancelled = true; window.clearInterval(timer); };
  }, [refreshKey]);
  return state;
}

function BeatFinder({ onOpenBeat }) {
  const { options } = useFilters();
  const [value, setValue] = useState("");
  const beats = options?.beats || [];

  const submit = (text) => {
    const beat = normalizeBeat(text);
    if (beats.some((b) => b.beat === beat)) {
      onOpenBeat(beat);
      setValue("");
    }
  };

  return (
    <label className="beat-finder">
      <Icon name="search" size={15} />
      <input
        list="beat-options"
        inputMode="numeric"
        placeholder="Find beat…"
        value={value}
        aria-label="Find a police beat by number"
        onChange={(e) => { setValue(e.target.value); submit(e.target.value); }}
        onKeyDown={(e) => { if (e.key === "Enter") submit(value); }}
      />
      <datalist id="beat-options">
        {beats.slice(0, 300).map((b) => <option key={b.beat} value={b.beat}>{`${b.count} incidents · district ${b.district ?? "?"}`}</option>)}
      </datalist>
    </label>
  );
}

function Shell() {
  const [page, navigate] = useHashPage();
  const [navOpen, setNavOpen] = useState(false);
  const [refreshKey, setRefreshKey] = useState(0);
  const [selectedBeat, setSelectedBeat] = useState(null);
  const [assessments, setAssessments] = useState({});
  const health = useApiHealth(refreshKey);
  const lastSync = useSyncExternalStore(subscribeSync, getLastSync);
  const { options } = useFilters();

  const current = PAGES.find((p) => p.id === page) || PAGES[0];
  useEffect(() => { document.title = `${current.label} · GARUDA AI`; }, [current]);

  const go = useCallback((id) => { navigate(id); setNavOpen(false); window.scrollTo({ top: 0 }); }, [navigate]);
  const openBeat = useCallback((beat) => { setSelectedBeat(beat ? normalizeBeat(beat) : null); if (beat) go("map"); }, [go]);
  const selectOnMap = useCallback((beat) => setSelectedBeat(beat ? normalizeBeat(beat) : null), []);
  const onAssessed = useCallback((a) => setAssessments((prev) => ({ ...prev, [a.beat]: a })), []);

  const groups = useMemo(() => {
    const map = new Map();
    PAGES.forEach((p) => { if (!map.has(p.group)) map.set(p.group, []); map.get(p.group).push(p); });
    return [...map.entries()];
  }, []);

  const statusLabel = { checking: "Connecting", online: "API online", degraded: "API degraded", offline: "API offline" }[health.status];

  let content;
  switch (page) {
    case "map": content = <HotspotMapPage selectedBeat={selectedBeat} onSelectBeat={selectOnMap} assessments={assessments} onAssessed={onAssessed} />; break;
    case "analysis": content = <CrimeAnalysisPage onOpenBeat={openBeat} />; break;
    case "temporal": content = <TemporalPage />; break;
    case "model": content = <ModelEvaluationPage />; break;
    case "datasets": content = <DatasetsPage />; break;
    case "research": content = <ResearchPage />; break;
    default: content = <OverviewPage onOpenBeat={openBeat} onNavigate={go} assessments={assessments} />;
  }

  return (
    <div className={`app ${navOpen ? "nav-open" : ""}`}>
      <a className="skip-link" href="#main">Skip to content</a>

      <aside className="sidebar" aria-label="Primary">
        <div className="brand">
          <span className="brand-mark" aria-hidden="true">G</span>
          <div><strong>GARUDA AI</strong><span>Crime intelligence</span></div>
        </div>
        <nav>
          {groups.map(([group, items]) => (
            <div className="nav-group" key={group}>
              <p className="nav-label">{group}</p>
              {items.map((p) => (
                <button key={p.id} type="button" className={`nav-item ${page === p.id ? "active" : ""}`} aria-current={page === p.id ? "page" : undefined} onClick={() => go(p.id)}>
                  <Icon name={p.icon} size={18} />
                  <span>{p.label}</span>
                </button>
              ))}
            </div>
          ))}
        </nav>
        <div className="sidebar-foot">
          <span className={`status-dot status-${health.status}`} aria-hidden="true" />
          <div>
            <strong>{options ? "Chicago snapshot" : "Waiting for data"}</strong>
            <small>{options ? `${Number(options.records).toLocaleString()} observed records` : "Start the API to load data"}</small>
          </div>
        </div>
      </aside>
      {navOpen && <button type="button" className="scrim" aria-label="Close navigation" onClick={() => setNavOpen(false)} />}

      <div className="main-col">
        <header className="topbar">
          <button type="button" className="icon-btn menu-btn" aria-label="Open navigation" onClick={() => setNavOpen(true)}><Icon name="menu" size={20} /></button>
          <div className="topbar-title">
            <span>GARUDA / {current.group}</span>
            <h1>{current.label}</h1>
          </div>
          <div className="topbar-actions">
            <BeatFinder onOpenBeat={openBeat} />
            <div className={`api-pill api-${health.status}`} title={health.error || "API health is checked every 30 seconds"} role="status">
              <span className="status-dot" aria-hidden="true" />
              {statusLabel}
              {lastSync && health.status === "online" && <small>{lastSync.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</small>}
            </div>
            <button type="button" className="btn btn-ghost" onClick={() => setRefreshKey((k) => k + 1)} title="Reload data from the API">
              <Icon name="refresh" size={15} /> <span className="hide-sm">Refresh</span>
            </button>
          </div>
        </header>

        {health.status === "offline" && (
          <div className="banner banner-error" role="alert">
            <Icon name="alert" size={16} /> Can’t reach the GARUDA API. Start the backend (<code>uvicorn api.main:app --reload</code> from the project root) and press Refresh.
          </div>
        )}

        <main id="main" className="content" key={`${page}-${refreshKey}`}><Suspense fallback={<LoadingBlock label="Loading page…" height={240} />}>{content}</Suspense></main>
      </div>
    </div>
  );
}

export default function App() {
  return (
    <FiltersProvider>
      <Shell />
    </FiltersProvider>
  );
}
