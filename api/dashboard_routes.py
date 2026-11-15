"""Additive, read-only dashboard endpoints for GARUDA AI.

These routes only *read* the datasets and the evaluation artefacts that already
exist in the project. They never modify data, models or results, and they do
not change any existing endpoint in ``api/main.py``.

Everything returned here is computed from the loaded Chicago incident data or
read from ``results/``. Nothing is simulated or hard-coded.

Wired in from ``api/main.py``:

    from api.dashboard_routes import build_router
    app.include_router(build_router(load_chicago_data, BASE_DIR))
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import APIRouter, Query

# Same set the existing React app used to derive "violent_crime_count".
VIOLENT_TYPES = {
    "HOMICIDE",
    "ASSAULT",
    "BATTERY",
    "ROBBERY",
    "CRIM SEXUAL ASSAULT",
    "CRIMINAL SEXUAL ASSAULT",
    "KIDNAPPING",
    "ARSON",
    "INTIMIDATION",
    "STALKING",
    "OFFENSE INVOLVING CHILDREN",
}

WEEKDAY_LABELS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
ANOMALY_Z_THRESHOLD = 3.0
EXPECTED_COLUMNS = [
    "id", "case_number", "date", "primary_type", "description",
    "location_description", "arrest", "domestic", "beat", "district",
    "ward", "community_area", "latitude", "longitude",
]


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _num(value, digits=None):
    """JSON-safe number: NaN/inf/NA -> None, numpy -> python."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return None
        return round(value, digits) if digits is not None else value
    return value


def _py(value):
    """Convert any scalar pandas/numpy value to a JSON-safe python value."""
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        return None if pd.isna(value) else value.isoformat()
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return _num(value)
    if isinstance(value, float):
        return _num(value)
    return value


def _pct_change(recent, prior):
    if prior in (0, None) or recent is None:
        return None
    return round((recent - prior) / prior * 100.0, 2)


def _parse_types(value):
    if not value:
        return None
    parsed = {part.strip().upper() for part in str(value).split(",") if part.strip()}
    return parsed or None


def _clean_beat(value):
    if value is None:
        return None
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    return text or None


def _read_csv(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path, encoding="utf-8-sig")
    df.columns = [str(c).strip() for c in df.columns]
    rows = []
    for record in df.to_dict(orient="records"):
        rows.append({k: _py(v) for k, v in record.items()})
    return rows


def _read_json(path: Path):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8-sig") as handle:
        return json.load(handle)


# --------------------------------------------------------------------------
# router factory
# --------------------------------------------------------------------------
def build_router(load_chicago_data, base_dir: Path) -> APIRouter:
    router = APIRouter(tags=["dashboard"])
    base_dir = Path(base_dir)
    results_dir = base_dir / "results"
    chicago_path = base_dir / "data" / "chicago_crime_2025_2026.csv"
    cache: dict = {}

    # ---- prepared (cached) frame --------------------------------------
    def prepared() -> pd.DataFrame:
        raw = load_chicago_data()
        if cache.get("source") is raw:
            return cache["frame"]

        df = raw.copy()
        for column in EXPECTED_COLUMNS:
            if column not in df.columns:
                df[column] = np.nan

        df["date"] = pd.to_datetime(df["date"], errors="coerce")
        df["type"] = df["primary_type"].astype(str).str.strip().str.upper()
        df.loc[df["primary_type"].isna(), "type"] = "UNKNOWN"
        df["day"] = df["date"].dt.normalize()
        df["hour"] = df["date"].dt.hour
        df["weekday"] = df["date"].dt.weekday
        df["time_unknown"] = (
            (df["date"].dt.hour == 0)
            & (df["date"].dt.minute == 0)
            & (df["date"].dt.second == 0)
        )

        beat_num = pd.to_numeric(df["beat"], errors="coerce").round()
        df["beat_s"] = beat_num.astype("Int64").astype("string")
        df["district_n"] = pd.to_numeric(df["district"], errors="coerce").round().astype("Int64")

        truthy = {"true", "1", "t", "yes", "y"}
        df["arrest_b"] = df["arrest"].map(lambda v: str(v).strip().lower() in truthy)
        df["domestic_b"] = df["domestic"].map(lambda v: str(v).strip().lower() in truthy)
        df["violent"] = df["type"].isin(VIOLENT_TYPES)
        df["has_coords"] = df["latitude"].notna() & df["longitude"].notna()

        valid_dates = df["date"].dropna()
        if len(valid_dates):
            data_start = valid_dates.min()
            data_end = valid_dates.max()
            first_day = data_start.normalize()
            end_day = data_end.normalize()
            # A last day that stops before 23:00 is treated as incomplete.
            last_complete = end_day if data_end.hour >= 23 else end_day - pd.Timedelta(days=1)
        else:
            data_start = data_end = first_day = end_day = last_complete = None

        cache["source"] = raw
        cache["frame"] = df
        cache["bounds"] = {
            "start": data_start,
            "end": data_end,
            "first_day": first_day,
            "end_day": end_day,
            "last_complete_day": last_complete,
            "last_day_partial": bool(
                data_end is not None and last_complete is not None and last_complete < end_day
            ),
        }
        return df

    def bounds():
        prepared()
        return cache["bounds"]

    # ---- filtering -----------------------------------------------------
    def apply_filters(
        df,
        start_date=None,
        end_date=None,
        crime_types=None,
        district=None,
        beat=None,
        arrest=None,
        hour_from=None,
        hour_to=None,
    ):
        mask = pd.Series(True, index=df.index)

        if start_date:
            start = pd.to_datetime(start_date, errors="coerce")
            if not pd.isna(start):
                mask &= df["date"] >= start

        if end_date:
            end = pd.to_datetime(end_date, errors="coerce")
            if not pd.isna(end):
                if len(str(end_date).strip()) <= 10:  # date only -> inclusive day
                    mask &= df["date"] < (end + pd.Timedelta(days=1))
                else:
                    mask &= df["date"] <= end

        types = _parse_types(crime_types)
        if types:
            mask &= df["type"].isin(types)

        if district is not None:
            mask &= df["district_n"] == district

        if beat:
            mask &= df["beat_s"] == _clean_beat(beat)

        if arrest is not None:
            mask &= df["arrest_b"] == bool(arrest)

        if hour_from is not None and hour_to is not None and hour_from != hour_to:
            hours = df["hour"]
            if hour_from < hour_to:
                hour_mask = (hours >= hour_from) & (hours < hour_to)
            else:  # wraps past midnight, e.g. 18 -> 6
                hour_mask = (hours >= hour_from) | (hours < hour_to)
            mask &= hour_mask & ~df["time_unknown"]

        return df[mask]

    def filters_echo(**kwargs):
        return {k: v for k, v in kwargs.items() if v not in (None, "")}

    # ---- shared aggregations -------------------------------------------
    def beat_table(f: pd.DataFrame) -> pd.DataFrame:
        f = f.dropna(subset=["beat_s"])
        if f.empty:
            return pd.DataFrame()

        coords = f[f["has_coords"]]
        grouped = f.groupby("beat_s").agg(
            count=("type", "size"),
            arrests=("arrest_b", "sum"),
            violent=("violent", "sum"),
        )
        district_of = (
            f.groupby(["beat_s", "district_n"]).size().reset_index(name="n")
            .sort_values(["beat_s", "n"], ascending=[True, False])
            .drop_duplicates("beat_s")
            .set_index("beat_s")["district_n"]
            .rename("district")
        )
        centre = coords.groupby("beat_s").agg(
            latitude=("latitude", "median"),
            longitude=("longitude", "median"),
            coord_records=("latitude", "size"),
        )
        top_type = (
            f.groupby(["beat_s", "type"]).size().reset_index(name="n")
            .sort_values(["beat_s", "n"], ascending=[True, False])
            .drop_duplicates("beat_s")
            .set_index("beat_s")["type"]
            .rename("top_category")
        )
        table = grouped.join(district_of).join(centre).join(top_type)
        table["arrest_rate"] = table["arrests"] / table["count"]
        table["violent_share"] = table["violent"] / table["count"]
        table["share"] = table["count"] / table["count"].sum()
        return table.sort_values("count", ascending=False).reset_index()

    def daily_frame(f: pd.DataFrame) -> pd.DataFrame:
        f = f.dropna(subset=["day"])
        if f.empty:
            return pd.DataFrame()
        b = bounds()
        days = pd.date_range(f["day"].min(), f["day"].max(), freq="D")
        g = (
            f.groupby("day")
            .agg(
                count=("type", "size"),
                violent=("violent", "sum"),
                arrests=("arrest_b", "sum"),
                domestic=("domestic_b", "sum"),
            )
            .reindex(days, fill_value=0)
        )
        g.index.name = "day"
        g["weekday"] = g.index.weekday
        g["partial"] = g.index > b["last_complete_day"]

        complete = g[~g["partial"]]
        med = complete.groupby("weekday")["count"].median()
        n_wd = complete.groupby("weekday")["count"].size()
        usable = {w: float(med[w]) for w in med.index if n_wd.get(w, 0) >= 3}
        g["expected"] = g["weekday"].map(usable)

        resid = (complete["count"] - complete["weekday"].map(usable)).dropna()
        scale = 0.0
        if len(resid) >= 7:
            scale = 1.4826 * float(np.median(np.abs(resid - np.median(resid))))
        if scale > 0:
            g["z"] = (g["count"] - g["expected"]) / scale
            g.loc[g["partial"], "z"] = np.nan
        else:
            g["z"] = np.nan
        return g

    def period_series(f, granularity, top_types, start_date, end_date):
        f = f.dropna(subset=["day"])
        if f.empty:
            return []
        b = bounds()

        if granularity == "weekly":
            key = f["day"] - pd.to_timedelta(f["day"].dt.weekday, unit="D")
        elif granularity == "monthly":
            key = f["day"].dt.to_period("M").dt.to_timestamp()
        else:
            key = f["day"]

        counts = f.groupby(key).size()
        by_type = (
            f[f["type"].isin(top_types)].groupby([key, "type"]).size().unstack(fill_value=0)
            if top_types else pd.DataFrame()
        )

        if granularity == "weekly":
            index = pd.date_range(counts.index.min(), counts.index.max(), freq="7D")
        elif granularity == "monthly":
            index = pd.date_range(counts.index.min(), counts.index.max(), freq="MS")
        else:
            index = pd.date_range(counts.index.min(), counts.index.max(), freq="D")
        counts = counts.reindex(index, fill_value=0)
        if not by_type.empty:
            by_type = by_type.reindex(index, fill_value=0)

        eff_start = b["first_day"]
        eff_end = b["last_complete_day"]
        s = pd.to_datetime(start_date, errors="coerce") if start_date else pd.NaT
        e = pd.to_datetime(end_date, errors="coerce") if end_date else pd.NaT
        if not pd.isna(s):
            eff_start = max(eff_start, s.normalize())
        if not pd.isna(e):
            eff_end = min(eff_end, e.normalize())

        rows = []
        for ts, value in counts.items():
            if granularity == "weekly":
                p_end = ts + pd.Timedelta(days=6)
                label = ts.strftime("%Y-%m-%d")
            elif granularity == "monthly":
                p_end = ts + pd.offsets.MonthEnd(0)
                label = ts.strftime("%Y-%m")
            else:
                p_end = ts
                label = ts.strftime("%Y-%m-%d")
            row = {
                "period": label,
                "count": int(value),
                "partial": bool(ts < eff_start or p_end > eff_end),
            }
            if not by_type.empty:
                for t in top_types:
                    row[t] = int(by_type[t].loc[ts]) if t in by_type.columns else 0
            rows.append(row)
        return rows

    # ======================================================================
    # GET /chicago/filter-options
    # ======================================================================
    @router.get("/chicago/filter-options")
    def chicago_filter_options():
        df = prepared()
        b = bounds()

        categories = df["type"].value_counts()
        districts = df.dropna(subset=["district_n"]).groupby("district_n").size()
        beats = (
            df.dropna(subset=["beat_s"]).groupby("beat_s")
            .agg(count=("type", "size"), district=("district_n", "first"))
            .reset_index()
            .sort_values("count", ascending=False)
        )

        return {
            "status": "success",
            "source": "Local Chicago crime dataset",
            "records": int(len(df)),
            "date_range": {
                "start": _py(b["start"]),
                "end": _py(b["end"]),
                "last_complete_day": _py(b["last_complete_day"]),
                "last_day_partial": b["last_day_partial"],
            },
            "categories": [{"category": str(k), "count": int(v)} for k, v in categories.items()],
            "districts": [{"district": int(k), "count": int(v)} for k, v in districts.items()],
            "beats": [
                {"beat": str(r.beat_s), "district": _num(r.district), "count": int(r.count)}
                for r in beats.itertuples()
            ],
        }

    # ======================================================================
    # GET /chicago/explore  - one consistent aggregate for every dashboard chart
    # ======================================================================
    @router.get("/chicago/explore")
    def chicago_explore(
        start_date: str | None = Query(None),
        end_date: str | None = Query(None),
        crime_types: str | None = Query(None, description="comma separated primary types"),
        district: int | None = Query(None),
        beat: str | None = Query(None),
        arrest: bool | None = Query(None),
        hour_from: int | None = Query(None, ge=0, le=24),
        hour_to: int | None = Query(None, ge=0, le=24),
        granularity: str = Query("daily"),
        top_n: int = Query(5, ge=1, le=8),
    ):
        if granularity not in {"daily", "weekly", "monthly"}:
            return {"status": "error", "message": "granularity must be daily, weekly, or monthly"}

        df = prepared()
        b = bounds()
        f = apply_filters(df, start_date, end_date, crime_types, district, beat, arrest, hour_from, hour_to)

        applied = filters_echo(
            start_date=start_date, end_date=end_date, crime_types=crime_types,
            district=district, beat=beat, arrest=arrest, hour_from=hour_from, hour_to=hour_to,
        )

        total = int(len(f))
        with_coords = int(f["has_coords"].sum()) if total else 0

        response = {
            "status": "success",
            "source": "Observed Chicago crime records",
            "filters_applied": applied,
            "dataset": {
                "total_records": int(len(df)),
                "start": _py(b["start"]),
                "end": _py(b["end"]),
                "last_complete_day": _py(b["last_complete_day"]),
                "last_day_partial": b["last_day_partial"],
            },
            "totals": {
                "records": total,
                "with_coordinates": with_coords,
                "missing_coordinates": total - with_coords,
                "arrests": int(f["arrest_b"].sum()) if total else 0,
                "domestic": int(f["domestic_b"].sum()) if total else 0,
                "violent": int(f["violent"].sum()) if total else 0,
                "beats": int(f["beat_s"].nunique()) if total else 0,
                "districts": int(f["district_n"].nunique()) if total else 0,
                "categories": int(f["type"].nunique()) if total else 0,
            },
        }

        if total == 0:
            response.update({
                "categories": [], "series": [], "daily": [], "by_hour": [], "by_weekday": [],
                "top_beats": [], "top_districts": [], "top_locations": [], "anomalies": [],
                "recent_vs_prior": None, "series_categories": [],
                "time_unknown": {"records": 0, "share": None},
            })
            response["totals"].update({"arrest_rate": None, "domestic_rate": None, "violent_share": None})
            return response

        t = response["totals"]
        t["arrest_rate"] = round(t["arrests"] / total, 4)
        t["domestic_rate"] = round(t["domestic"] / total, 4)
        t["violent_share"] = round(t["violent"] / total, 4)

        # categories (all, sorted)
        cats = f["type"].value_counts()
        response["categories"] = [
            {"category": str(k), "count": int(v), "share": round(int(v) / total, 4)}
            for k, v in cats.items()
        ]
        top_types = [str(k) for k in cats.head(top_n).index]
        response["series_categories"] = top_types

        # time series at requested granularity
        response["series"] = period_series(f, granularity, top_types, start_date, end_date)

        # daily detail (sparklines, expected baseline, anomalies)
        g = daily_frame(f)
        daily_rows, anomalies = [], []
        if not g.empty:
            for ts, r in g.iterrows():
                daily_rows.append({
                    "date": ts.strftime("%Y-%m-%d"),
                    "count": int(r["count"]),
                    "violent": int(r["violent"]),
                    "arrests": int(r["arrests"]),
                    "domestic": int(r["domestic"]),
                    "partial": bool(r["partial"]),
                    "expected": _num(r["expected"], 1),
                })
            flagged = g[(~g["partial"]) & (g["z"].abs() >= ANOMALY_Z_THRESHOLD)].copy()
            flagged = flagged.reindex(flagged["z"].abs().sort_values(ascending=False).index).head(8)
            for ts, r in flagged.iterrows():
                expected = _num(r["expected"], 1)
                anomalies.append({
                    "date": ts.strftime("%Y-%m-%d"),
                    "weekday": WEEKDAY_LABELS[int(r["weekday"])],
                    "count": int(r["count"]),
                    "expected": expected,
                    "deviation_pct": _pct_change(int(r["count"]), expected),
                    "z_score": _num(r["z"], 2),
                    "direction": "above" if r["z"] > 0 else "below",
                })
        response["daily"] = daily_rows
        response["anomalies"] = anomalies
        response["anomaly_method"] = {
            "name": "Robust weekday-baseline outlier",
            "description": (
                "Each complete day is compared with the median for the same weekday; "
                "deviations are scaled by the median absolute deviation. "
                "This is a descriptive statistic, not the Isolation Forest model."
            ),
            "z_threshold": ANOMALY_Z_THRESHOLD,
        }

        # last 7 complete days vs the 7 before
        recent_vs_prior = None
        if not g.empty:
            complete = g[~g["partial"]]
            if len(complete) >= 14:
                last = complete.index.max()
                recent = complete.loc[last - pd.Timedelta(days=6): last]
                prior = complete.loc[last - pd.Timedelta(days=13): last - pd.Timedelta(days=7)]
                if len(recent) == 7 and len(prior) == 7:
                    metrics = {}
                    for col in ["count", "violent", "arrests", "domestic"]:
                        rv, pv = int(recent[col].sum()), int(prior[col].sum())
                        metrics["records" if col == "count" else col] = {
                            "recent": rv, "prior": pv, "change_pct": _pct_change(rv, pv),
                        }
                    recent_vs_prior = {
                        "window_days": 7,
                        "recent_start": recent.index.min().strftime("%Y-%m-%d"),
                        "recent_end": recent.index.max().strftime("%Y-%m-%d"),
                        "prior_start": prior.index.min().strftime("%Y-%m-%d"),
                        "prior_end": prior.index.max().strftime("%Y-%m-%d"),
                        "metrics": metrics,
                    }
        response["recent_vs_prior"] = recent_vs_prior

        # hour of day (records stamped exactly 00:00:00 are excluded)
        known = f[~f["time_unknown"] & f["hour"].notna()]
        hour_counts = known.groupby("hour").size().reindex(range(24), fill_value=0)
        response["by_hour"] = [{"hour": int(h), "count": int(c)} for h, c in hour_counts.items()]
        unknown = int(f["time_unknown"].sum())
        response["time_unknown"] = {"records": unknown, "share": round(unknown / total, 4)}

        # day of week
        wd = f.dropna(subset=["weekday"]).groupby("weekday").size().reindex(range(7), fill_value=0)
        response["by_weekday"] = [
            {"weekday": int(i), "label": WEEKDAY_LABELS[int(i)], "count": int(c)} for i, c in wd.items()
        ]

        # beats / districts / locations
        beats = beat_table(f).head(15)
        response["top_beats"] = [
            {
                "beat": str(r.beat_s),
                "district": _num(r.district),
                "count": int(r.count),
                "share": round(float(r.share), 4),
                "latitude": _num(r.latitude, 6),
                "longitude": _num(r.longitude, 6),
                "top_category": _py(r.top_category),
            }
            for r in beats.itertuples()
        ]
        dist = f.dropna(subset=["district_n"]).groupby("district_n").size().sort_values(ascending=False).head(10)
        response["top_districts"] = [{"district": int(k), "count": int(v)} for k, v in dist.items()]
        loc = f["location_description"].dropna().astype(str).str.strip().str.upper()
        loc = loc[loc != ""].value_counts().head(8)
        response["top_locations"] = [{"location": str(k), "count": int(v)} for k, v in loc.items()]

        return response

    # ======================================================================
    # GET /chicago/heatmap - observed incident density (grid aggregated)
    # ======================================================================
    @router.get("/chicago/heatmap")
    def chicago_heatmap(
        start_date: str | None = Query(None),
        end_date: str | None = Query(None),
        crime_types: str | None = Query(None),
        district: int | None = Query(None),
        beat: str | None = Query(None),
        arrest: bool | None = Query(None),
        hour_from: int | None = Query(None, ge=0, le=24),
        hour_to: int | None = Query(None, ge=0, le=24),
        cell: float = Query(0.004, ge=0.0005, le=0.05, description="grid cell size in degrees"),
        max_cells: int = Query(6000, ge=100, le=20000),
    ):
        df = prepared()
        f = apply_filters(df, start_date, end_date, crime_types, district, beat, arrest, hour_from, hour_to)
        total = int(len(f))
        plotted = f[f["has_coords"]]

        if plotted.empty:
            return {
                "status": "success", "source": "Observed Chicago crime records",
                "method": "Grid-cell aggregation of recorded incident coordinates",
                "cell_size_degrees": cell, "records_matching": total, "records_plotted": 0,
                "records_missing_coordinates": total, "cells": 0, "max_count": 0, "points": [],
            }

        lat_bin = np.floor(plotted["latitude"] / cell).astype(int)
        lon_bin = np.floor(plotted["longitude"] / cell).astype(int)
        grid = (
            plotted.assign(_lat=lat_bin, _lon=lon_bin)
            .groupby(["_lat", "_lon"])
            .agg(count=("type", "size"), latitude=("latitude", "mean"), longitude=("longitude", "mean"))
            .reset_index(drop=True)
            .sort_values("count", ascending=False)
        )
        cells_total = int(len(grid))
        grid = grid.head(max_cells)

        return {
            "status": "success",
            "source": "Observed Chicago crime records",
            "method": "Grid-cell aggregation of recorded incident coordinates",
            "cell_size_degrees": cell,
            "records_matching": total,
            "records_plotted": int(len(plotted)),
            "records_missing_coordinates": total - int(len(plotted)),
            "cells": cells_total,
            "cells_returned": int(len(grid)),
            "max_count": int(grid["count"].max()),
            "points": [
                [round(float(r.latitude), 6), round(float(r.longitude), 6), int(r.count)]
                for r in grid.itertuples()
            ],
        }

    # ======================================================================
    # GET /chicago/beats - beat-level table
    # ======================================================================
    @router.get("/chicago/beats")
    def chicago_beats(
        start_date: str | None = Query(None),
        end_date: str | None = Query(None),
        crime_types: str | None = Query(None),
        district: int | None = Query(None),
        arrest: bool | None = Query(None),
        hour_from: int | None = Query(None, ge=0, le=24),
        hour_to: int | None = Query(None, ge=0, le=24),
        limit: int = Query(300, ge=1, le=500),
    ):
        df = prepared()
        f = apply_filters(df, start_date, end_date, crime_types, district, None, arrest, hour_from, hour_to)
        table = beat_table(f)
        if table.empty:
            return {"status": "success", "source": "Observed Chicago crime records",
                    "method": "Beat-level aggregation", "total_beats": 0, "beats": []}

        rows = []
        for rank, r in enumerate(table.head(limit).itertuples(), start=1):
            rows.append({
                "rank": rank,
                "beat": str(r.beat_s),
                "district": _num(r.district),
                "count": int(r.count),
                "share": round(float(r.share), 4),
                "arrest_rate": round(float(r.arrest_rate), 4),
                "violent_share": round(float(r.violent_share), 4),
                "top_category": _py(r.top_category),
                "latitude": _num(r.latitude, 6),
                "longitude": _num(r.longitude, 6),
                "coordinate_records": _num(r.coord_records),
            })
        return {
            "status": "success",
            "source": "Observed Chicago crime records",
            "method": "Beat-level aggregation of observed incidents (historical counts, not predicted risk)",
            "total_beats": int(len(table)),
            "returned_beats": len(rows),
            "beats": rows,
        }

    # ======================================================================
    # GET /chicago/incidents - recent incidents table
    # ======================================================================
    @router.get("/chicago/incidents")
    def chicago_incidents(
        start_date: str | None = Query(None),
        end_date: str | None = Query(None),
        crime_types: str | None = Query(None),
        district: int | None = Query(None),
        beat: str | None = Query(None),
        arrest: bool | None = Query(None),
        hour_from: int | None = Query(None, ge=0, le=24),
        hour_to: int | None = Query(None, ge=0, le=24),
        q: str | None = Query(None, description="text search in description/location"),
        limit: int = Query(100, ge=1, le=500),
    ):
        df = prepared()
        f = apply_filters(df, start_date, end_date, crime_types, district, beat, arrest, hour_from, hour_to)

        if q and q.strip():
            needle = q.strip().lower()
            hay = (
                f["description"].astype(str).str.lower() + " "
                + f["location_description"].astype(str).str.lower() + " "
                + f["type"].str.lower() + " "
                + f["case_number"].astype(str).str.lower()
            )
            f = f[hay.str.contains(needle, regex=False)]

        total = int(len(f))
        f = f.sort_values("date", ascending=False).head(limit)

        records = []
        for r in f.itertuples():
            records.append({
                "id": _py(r.id),
                "case_number": _py(r.case_number),
                "date": _py(r.date),
                "primary_type": _py(r.type),
                "description": _py(r.description),
                "location_description": _py(r.location_description),
                "arrest": bool(r.arrest_b),
                "domestic": bool(r.domestic_b),
                "beat": _py(r.beat_s),
                "district": _num(r.district_n),
                "latitude": _num(r.latitude, 6),
                "longitude": _num(r.longitude, 6),
                "time_unknown": bool(r.time_unknown),
            })
        return {
            "status": "success",
            "source": "Observed Chicago crime records",
            "total_matching_records": total,
            "returned_records": len(records),
            "records": records,
        }

    # ======================================================================
    # GET /chicago/data-quality
    # ======================================================================
    @router.get("/chicago/data-quality")
    def chicago_data_quality():
        df = prepared()
        b = bounds()
        n = int(len(df))
        raw_columns = len(load_chicago_data().columns)

        completeness = []
        for column in EXPECTED_COLUMNS:
            missing = int(df[column].isna().sum())
            completeness.append({
                "column": column, "missing": missing,
                "missing_pct": round(missing / n * 100, 2) if n else None,
            })

        file_info = {"file": chicago_path.name, "size_bytes": None, "modified_utc": None}
        if chicago_path.exists():
            stat = chicago_path.stat()
            file_info["size_bytes"] = int(stat.st_size)
            file_info["modified_utc"] = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()

        unknown = int(df["time_unknown"].sum())
        valid_dates = int(df["date"].notna().sum())
        has_coords = int(df["has_coords"].sum())

        notes = []
        if b["last_day_partial"]:
            notes.append(
                f"The dataset ends at {b['end'].strftime('%Y-%m-%d %H:%M')}, so "
                f"{b['end_day'].strftime('%Y-%m-%d')} is an incomplete day and is excluded "
                "from baseline and anomaly calculations."
            )
        if n and unknown / n >= 0.01:
            notes.append(
                f"{unknown:,} records ({unknown / n * 100:.1f}%) are stamped exactly 00:00:00. "
                "The source often uses midnight when the time is unknown, so these records are "
                "left out of hour-of-day views."
            )
        if n and (n - has_coords) / n >= 0.005:
            notes.append(
                f"{n - has_coords:,} records ({(n - has_coords) / n * 100:.1f}%) have no coordinates "
                "and cannot appear on the map; they are still counted in totals and charts."
            )
        notes.append(
            "The dataset is a 50,000-row snapshot of the Chicago incident feed; it is not guaranteed "
            "to be the complete city record for this period."
            if n == 50000 else
            "Row counts describe the locally loaded snapshot, not necessarily the full city record."
        )

        return {
            "status": "success",
            "dataset": {**file_info, "rows": n, "columns": raw_columns},
            "dates": {
                "start": _py(b["start"]),
                "end": _py(b["end"]),
                "days_spanned": int((b["end_day"] - b["first_day"]).days + 1) if b["end_day"] is not None else None,
                "valid_dated_records": valid_dates,
                "last_complete_day": _py(b["last_complete_day"]),
                "last_day_partial": b["last_day_partial"],
                "midnight_stamped_records": unknown,
                "midnight_stamped_share": round(unknown / n, 4) if n else None,
            },
            "coordinates": {
                "with_coordinates": has_coords,
                "missing_coordinates": n - has_coords,
                "missing_pct": round((n - has_coords) / n * 100, 2) if n else None,
                "latitude_range": [_num(df["latitude"].min(), 5), _num(df["latitude"].max(), 5)],
                "longitude_range": [_num(df["longitude"].min(), 5), _num(df["longitude"].max(), 5)],
            },
            "duplicates": {
                "duplicate_ids": int(df["id"].duplicated().sum()),
                "records_sharing_case_number": int(df["case_number"].duplicated(keep=False).sum()),
            },
            "cardinality": {
                "categories": int(df["type"].nunique()),
                "beats": int(df["beat_s"].nunique()),
                "districts": int(df["district_n"].nunique()),
            },
            "completeness": completeness,
            "notes": notes,
        }

    # ======================================================================
    # GET /model/evaluation - read-only view of results/strict_v1 + results/xai
    # ======================================================================
    @router.get("/model/evaluation")
    def model_evaluation():
        strict = results_dir / "strict_v1"
        xai = results_dir / "xai"

        files = {
            "metadata": strict / "strict_run_metadata.json",
            "split_audit": strict / "strict_split_audit.json",
            "models": strict / "strict_model_comparison.csv",
            "ablation_summary": strict / "strict_repeated_seed_summary.csv",
            "thresholds": strict / "strict_threshold_sensitivity.csv",
            "feature_importance": xai / "garuda_xgboost_feature_importance.csv",
        }

        missing = [str(p.relative_to(base_dir)).replace("\\", "/") for p in files.values() if not p.exists()]

        metadata = _read_json(files["metadata"])
        split = _read_json(files["split_audit"])

        baseline = None
        if split and isinstance(split.get("test_target_distribution"), dict):
            dist = {str(k): int(v) for k, v in split["test_target_distribution"].items()}
            total = sum(dist.values())
            if total:
                majority_label = max(dist, key=dist.get)
                baseline = {
                    "test_rows": total,
                    "majority_class": majority_label,
                    "majority_class_accuracy": round(dist[majority_label] / total, 4),
                    "positive_rate": round(dist.get("1", 0) / total, 4),
                    "chance_roc_auc": 0.5,
                }

        return {
            "status": "success",
            "source": "results/strict_v1 and results/xai (read-only)",
            "protocol": metadata,
            "split_audit": split,
            "baseline": baseline,
            "models": _read_csv(files["models"]) or [],
            "ablation_summary": _read_csv(files["ablation_summary"]) or [],
            "thresholds": _read_csv(files["thresholds"]) or [],
            "feature_importance": _read_csv(files["feature_importance"]) or [],
            "missing_files": missing,
        }

    return router
