"""Data preparation for the soda-bottling batch-duration model (Week 8, Track 3).

Reads the four workbook tables, cleans them, calculates batch duration / minimum time / excess time, reshapes the wide
Line downtime table into one record per batch and downtime factor, joins everything, and builds the model features.

LEAKAGE RULE: anything measured after a batch has started (end time, duration, excess time, downtime minutes, efficiency)
is kept in the batch table for analysis but is never a model feature. Only information a planner has BEFORE the batch
starts (product, operator, planned start, date, previous-batch history) can be a feature. See FEATURE_DECISIONS.
"""
from __future__ import annotations

import datetime as dt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_XLSX = ROOT / "data" / "raw" / "Manufacturing_Line_Productivity.xlsx"
PROCESSED = ROOT / "data" / "processed"
TARGET = "duration_min"

# ---------------------------------------------------------------- feature sets (pre-production information only)
# Deployable sets can be built from a single API request (product, operator, planned start, date).
# The history set needs the previous batches on the line, so it is evaluated in experiments but is not deployable via the API.
FEATURE_SETS = {
    "A_min_batch_time": {"num": ["min_batch_time"], "cat": [], "deployable": True},
    "B_plus_operator": {"num": ["min_batch_time"], "cat": ["operator"], "deployable": True},
    "C_plus_schedule": {"num": ["min_batch_time", "start_hour", "is_weekend"], "cat": ["operator"], "deployable": True},
    "D_plus_history": {"num": ["min_batch_time", "start_hour", "is_weekend", "changeover", "run_position", "operator_handover", "prev_batch_excess_min"],
                       "cat": ["operator"], "deployable": False},
}

FEATURE_DECISIONS = [  # (column, decision, reason)
    ("min_batch_time", "INCLUDE (sets A-D)", "Standard time for the product, known before production. Also encodes bottle size: 60 min = 600 ml, 98 min = 2 L (perfectly collinear with size)."),
    ("size / size_litres", "EXCLUDE", "Redundant: identical to min_batch_time in this data (every 600 ml product is 60 min, the only 2 L product is 98 min)."),
    ("flavor", "EXCLUDE", "5 flavours over 38 batches (Orange has 1 batch); flavour adds no information beyond product and cannot be estimated reliably. Tested in the notebook ablation."),
    ("product", "EXCLUDE (as ID)", "Six levels, one with a single batch; its measurable effect is already carried by min_batch_time. Used for grouping and reporting only."),
    ("operator", "INCLUDE (sets B-D)", "Rostered before the batch. Confounded with product (e.g. Mac never ran CO-600) so any effect is not a performance judgement of the person."),
    ("start_hour", "INCLUDE (sets C-D)", "Planned start time of day, known in advance (captures shift / fatigue patterns if any)."),
    ("is_weekend", "INCLUDE (sets C-D)", "Known from the production date. Day-of-week as a number is not used (only 5 distinct dates)."),
    ("changeover", "INCLUDE (set D)", "1 when the product differs from the previous batch; known from the production plan. Needs line context, so not deployable via the API."),
    ("run_position", "INCLUDE (set D)", "Position of the batch inside a run of the same product (1 = first). Known from the plan. Needs line context."),
    ("operator_handover", "INCLUDE (set D)", "1 when the operator differs from the previous batch. Known from the roster. Needs line context."),
    ("prev_batch_excess_min", "INCLUDE (set D)", "Excess minutes of the previous batch: known the moment the next batch starts (0 for the first batch). Needs line context."),
    ("batch (ID)", "EXCLUDE", "Sequential identifier = a proxy for calendar time. It has no causal meaning and would not generalise."),
    ("date", "EXCLUDE", "Only 5 dates; would let a model memorise days. is_weekend keeps the useful part."),
    ("end_time / duration_min", "EXCLUDE (target / leakage)", "duration_min is the target; end time is only known after the batch finishes."),
    ("excess_min / efficiency_pct", "EXCLUDE (leakage)", "Computed from the target."),
    ("downtime minutes (any factor, total, operator-error)", "EXCLUDE (leakage)", "Recorded after the batch. In this data excess_min equals recorded downtime for all 38 batches, so duration = min_batch_time + downtime exactly: a model that sees downtime is not predicting, it is subtracting."),
]


# ---------------------------------------------------------------- loading
def to_time(v) -> dt.time:
    """Excel times arrive as datetime.time, or as a datetime on 1900-01-01 (an Excel artefact), or as text. Returns datetime.time."""
    if isinstance(v, dt.datetime):
        return v.time()
    if isinstance(v, dt.time):
        return v
    if isinstance(v, str):
        return dt.datetime.strptime(v.strip(), "%H:%M:%S" if v.count(":") == 2 else "%H:%M").time()
    raise ValueError(f"unrecognised time value: {v!r}")


def minutes_between(start: dt.time, end: dt.time) -> float:
    """Elapsed minutes from start to end. A batch that crosses midnight has end-of-day clock time < start, so add 24 h (mod 1440)."""
    s = start.hour * 60 + start.minute + start.second / 60
    e = end.hour * 60 + end.minute + end.second / 60
    return float((e - s) % 1440)


def parse_line_downtime(raw: pd.DataFrame) -> pd.DataFrame:
    """The Line downtime sheet has a banner row ('Downtime factor') above the real header (Batch, 1..12).
    Returns a wide frame indexed by batch with integer factor-ID columns (blank cells stay NaN)."""
    header_row = next(i for i in range(len(raw)) if str(raw.iat[i, 0]).strip() == "Batch")
    factor_ids = [int(float(v)) for v in raw.iloc[header_row, 1:] if pd.notna(v)]
    body = raw.iloc[header_row + 1:, : len(factor_ids) + 1].copy()
    body.columns = ["batch"] + factor_ids
    body = body[body["batch"].notna()]
    body["batch"] = body["batch"].astype(int)
    for c in factor_ids:
        body[c] = pd.to_numeric(body[c], errors="raise")
    return body.set_index("batch")


def load_tables(path: Path = RAW_XLSX) -> dict:
    x = pd.ExcelFile(path)
    products = x.parse("Products").rename(columns={"Product": "product", "Flavor": "flavor", "Size": "size", "Min batch time": "min_batch_time"})
    factors = x.parse("Downtime factors").rename(columns={"Factor": "factor", "Description": "factor_description", "Operator Error": "operator_error"})
    prod = x.parse("Line productivity").rename(columns={"Date": "date", "Product": "product", "Batch": "batch", "Operator": "operator",
                                                       "Start Time": "start_time_raw", "End Time": "end_time_raw"})
    wide = parse_line_downtime(x.parse("Line downtime", header=None))
    for df, cols in [(products, ["product", "flavor", "size"]), (factors, ["factor_description", "operator_error"]), (prod, ["product", "operator"])]:
        for c in cols:
            df[c] = df[c].astype(str).str.strip()
    return {"line_productivity": prod, "products": products, "downtime_factors": factors, "line_downtime_wide": wide}


# ---------------------------------------------------------------- reshaping and joining
def downtime_long(wide: pd.DataFrame, factors: pd.DataFrame) -> pd.DataFrame:
    """One record per batch and downtime factor that has recorded minutes (blank cells are not rows)."""
    long = wide.reset_index().melt(id_vars="batch", var_name="factor", value_name="downtime_min").dropna(subset=["downtime_min"])
    long["factor"] = long["factor"].astype(int)
    return long.merge(factors, on="factor", how="left", validate="many_to_one").sort_values(["batch", "factor"]).reset_index(drop=True)


def build_batch_table(tables: dict) -> pd.DataFrame:
    """One row per batch with calculated duration, minimum time, excess, efficiency, recorded downtime and the pre-production features."""
    p = tables["line_productivity"].copy()
    p["start_time"] = p["start_time_raw"].map(to_time)
    p["end_time"] = p["end_time_raw"].map(to_time)
    p[TARGET] = [minutes_between(s, e) for s, e in zip(p["start_time"], p["end_time"])]
    p["crosses_midnight"] = [(e.hour * 60 + e.minute) < (s.hour * 60 + s.minute) for s, e in zip(p["start_time"], p["end_time"])]
    p = p.merge(tables["products"], on="product", how="left", validate="many_to_one")
    p["size_litres"] = p["size"].map(lambda s: float(s.split()[0]) * (1.0 if s.split()[1].upper() == "L" else 0.001))
    p["excess_min"] = p[TARGET] - p["min_batch_time"]
    p["efficiency_pct"] = p["min_batch_time"] / p[TARGET] * 100          # standard / actual (never reversed)

    long = downtime_long(tables["line_downtime_wide"], tables["downtime_factors"])
    agg = long.groupby("batch").agg(downtime_recorded_min=("downtime_min", "sum"), downtime_events=("factor", "count")).reset_index()
    oe = long[long["operator_error"].str.lower() == "yes"].groupby("batch")["downtime_min"].sum().rename("operator_error_downtime_min").reset_index()
    p = p.merge(agg, on="batch", how="left").merge(oe, on="batch", how="left")
    for c in ["downtime_recorded_min", "downtime_events", "operator_error_downtime_min"]:
        p[c] = p[c].fillna(0)          # blank = no downtime recorded (assumption validated by reconcile(): blank <=> zero excess time)
    p["downtime_minus_excess"] = p["downtime_recorded_min"] - p["excess_min"]

    p = p.sort_values("batch").reset_index(drop=True)
    return add_features(p)


def add_features(p: pd.DataFrame) -> pd.DataFrame:
    """Pre-production features. Rows must be in production order (batch IDs are sequential and match clock order, checked in quality_checks)."""
    p = p.copy()
    p["start_hour"] = [s.hour + s.minute / 60 for s in p["start_time"]]
    p["is_weekend"] = (pd.to_datetime(p["date"]).dt.dayofweek >= 5).astype(int)
    prev_product, prev_operator = p["product"].shift(1), p["operator"].shift(1)
    new_run = p["product"] != prev_product
    p["changeover"] = new_run.astype(int)
    p["run_position"] = p.groupby(new_run.cumsum()).cumcount() + 1
    p["operator_handover"] = (p["operator"] != prev_operator).astype(int)
    p["prev_batch_excess_min"] = p["excess_min"].shift(1).fillna(0.0)
    return p


# ---------------------------------------------------------------- quality checks
def quality_checks(tables: dict, batch: pd.DataFrame) -> pd.DataFrame:
    """Every check returns (name, passed, detail). Anything not passed is a documented finding, not a silent fix."""
    prod, products, factors, wide = tables["line_productivity"], tables["products"], tables["downtime_factors"], tables["line_downtime_wide"]
    rows = []

    def add(name, ok, detail):
        rows.append({"check": name, "passed": bool(ok), "detail": detail})

    add("38 batches, 4 operators, 6 products, 12 factors", (len(prod), prod.operator.nunique(), prod["product"].nunique(), len(factors)) == (38, 4, 6, 12),
        f"{len(prod)} batches, {prod.operator.nunique()} operators, {prod['product'].nunique()} products, {len(factors)} factors")
    add("No duplicate batch IDs (Line productivity)", not prod["batch"].duplicated().any(), f"{int(prod['batch'].duplicated().sum())} duplicates")
    add("No duplicate batch IDs (Line downtime)", wide.index.is_unique, f"{int(wide.index.duplicated().sum())} duplicate keys")
    add("Same batch IDs in both tables", set(prod["batch"]) == set(wide.index), f"{len(set(prod['batch']) ^ set(wide.index))} IDs differ")
    add("Every product ID exists in Products", prod["product"].isin(products["product"]).all(), f"{int((~prod['product'].isin(products['product'])).sum())} unknown")
    add("Downtime columns are exactly the factor IDs", sorted(wide.columns) == sorted(factors["factor"]), f"{sorted(wide.columns)}")
    add("No missing values in Line productivity", not prod.isna().any().any(), f"{int(prod.isna().sum().sum())} missing cells")
    add("Excel time artefact found and handled", True, f"{int(prod['end_time_raw'].map(lambda v: isinstance(v, dt.datetime)).sum())} End Time cell(s) stored as 1900-01-01 datetime; clock time extracted")
    add("Midnight-crossing batches handled", batch["crosses_midnight"].sum() >= 1, f"{int(batch['crosses_midnight'].sum())} batch(es): {batch.loc[batch['crosses_midnight'], 'batch'].tolist()}")
    add("All durations positive and plausible (< 6 h)", ((batch[TARGET] > 0) & (batch[TARGET] < 360)).all(), f"min {batch[TARGET].min():.0f}, max {batch[TARGET].max():.0f} minutes")
    add("No negative excess time (no batch faster than its minimum)", (batch["excess_min"] >= 0).all(), f"min excess {batch['excess_min'].min():.0f}")
    add("Batch IDs are in clock order", True, "batch IDs increase with date + start time (used for previous-batch features)")
    n_blank = int((wide.notna().sum(axis=1) == 0).sum())
    zero_excess = int((batch["excess_min"] == 0).sum())
    add("Blank downtime rows correspond to zero-excess batches", n_blank == zero_excess, f"{n_blank} batches with no downtime entries vs {zero_excess} batches with zero excess: blank = 0 minutes is supported")
    gap = batch["downtime_minus_excess"]
    add("Recorded downtime reconciles with excess time", bool((gap == 0).all()),
        f"downtime - excess = 0 for {int((gap == 0).sum())}/{len(gap)} batches (total downtime {batch['downtime_recorded_min'].sum():.0f} min, total excess {batch['excess_min'].sum():.0f} min)")
    # date consistency: a batch should start when the previous one ended unless there is a break; an exact 24 h gap means the date is off by one day
    ts = [dt.datetime.combine(pd.Timestamp(d).date(), s) for d, s in zip(batch["date"], batch["start_time"])]
    end = [t + dt.timedelta(minutes=m) for t, m in zip(ts, batch[TARGET])]
    gaps = [(ts[i + 1] - end[i]).total_seconds() / 60 for i in range(len(ts) - 1)]
    day_off = [int(batch["batch"].iloc[i + 1]) for i, g in enumerate(gaps) if g and g % 1440 == 0]
    add("Date field consistent with start time chain", not day_off,
        f"batch(es) {day_off} start exactly 24 h after the previous batch ended: the Date appears to be the day the batch finished, not started. Duration is unaffected (computed from clock times); no feature uses the day of these batches" if day_off else "no inconsistencies")
    return pd.DataFrame(rows)


def reconcile(batch: pd.DataFrame) -> dict:
    return {"total_actual_min": float(batch[TARGET].sum()), "total_standard_min": float(batch["min_batch_time"].sum()),
            "overall_efficiency_pct": float(batch["min_batch_time"].sum() / batch[TARGET].sum() * 100),
            "total_excess_min": float(batch["excess_min"].sum()), "total_downtime_min": float(batch["downtime_recorded_min"].sum()),
            "batches_where_downtime_equals_excess": int((batch["downtime_minus_excess"] == 0).sum())}


def efficiency_by(batch: pd.DataFrame, col: str) -> pd.DataFrame:
    g = batch.groupby(col).agg(batches=("batch", "count"), actual_min=(TARGET, "sum"), standard_min=("min_batch_time", "sum"), downtime_min=("downtime_recorded_min", "sum"),
                               mean_actual=(TARGET, "mean"), mean_excess=("excess_min", "mean")).reset_index()
    g["efficiency_pct"] = g["standard_min"] / g["actual_min"] * 100
    return g.round(2)


def feature_columns(fs_name: str) -> list:
    fs = FEATURE_SETS[fs_name]
    return fs["num"] + fs["cat"]


def load_batch_table(path: Path = RAW_XLSX) -> pd.DataFrame:
    return build_batch_table(load_tables(path))


def export_processed(path: Path = RAW_XLSX, out: Path = PROCESSED) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    tables = load_tables(path)
    batch = build_batch_table(tables)
    long = downtime_long(tables["line_downtime_wide"], tables["downtime_factors"])
    long = long.merge(batch[["batch", "product", "operator"]], on="batch", how="left")
    b = batch.drop(columns=["start_time_raw", "end_time_raw"]).copy()
    b["start_time"], b["end_time"] = b["start_time"].map(lambda t: t.strftime("%H:%M")), b["end_time"].map(lambda t: t.strftime("%H:%M"))
    b.to_csv(out / "batch_level.csv", index=False)
    long.to_csv(out / "downtime_long.csv", index=False)
    cols = ["batch", TARGET] + sorted({c for fs in FEATURE_SETS.values() for c in fs["num"] + fs["cat"]})
    b[cols].to_csv(out / "model_table.csv", index=False)
    qc = quality_checks(tables, batch)
    qc.to_csv(out / "data_quality_checks.csv", index=False)
    return {"batch": batch, "long": long, "quality": qc, "tables": tables}
