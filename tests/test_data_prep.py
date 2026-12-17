"""Data-preparation tests: the calculations the assignment stresses (midnight, excess, efficiency direction, downtime reshape, leakage)."""
import datetime as dt
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data_prep import (FEATURE_SETS, TARGET, build_batch_table, downtime_long, efficiency_by, load_tables, minutes_between, parse_line_downtime,
                           quality_checks, reconcile, to_time)

T = load_tables()
B = build_batch_table(T)


def test_minutes_between_normal_and_midnight():
    assert minutes_between(dt.time(11, 50), dt.time(14, 5)) == 135
    assert minutes_between(dt.time(22, 55), dt.time(1, 5)) == 130        # crosses midnight
    assert minutes_between(dt.time(23, 59), dt.time(0, 1)) == 2


def test_excel_datetime_artefact_is_converted_to_clock_time():
    assert to_time(dt.datetime(1900, 1, 1, 1, 5)) == dt.time(1, 5)
    assert to_time("07:45:00") == dt.time(7, 45)


def test_row_counts_and_keys():
    assert len(B) == 38 and B["batch"].is_unique and B["operator"].nunique() == 4 and B["product"].nunique() == 6


def test_last_batch_crosses_midnight_and_is_130_minutes():
    r = B[B["batch"] == 422148].iloc[0]
    assert bool(r["crosses_midnight"]) and r[TARGET] == 130 and B["crosses_midnight"].sum() == 1


def test_excess_is_actual_minus_minimum_and_never_negative():
    assert ((B[TARGET] - B["min_batch_time"]) == B["excess_min"]).all() and (B["excess_min"] >= 0).all()
    assert B.loc[B["batch"] == 422111, "excess_min"].iloc[0] == 75


def test_overall_efficiency_is_standard_over_actual_not_reversed():
    r = reconcile(B)
    assert r["total_actual_min"] == 3858 and r["total_standard_min"] == 2470
    assert abs(r["overall_efficiency_pct"] - 2470 / 3858 * 100) < 1e-9 and r["overall_efficiency_pct"] < 100
    by_op = efficiency_by(B, "operator")
    assert (by_op["efficiency_pct"] < 100).all() and by_op["batches"].sum() == 38


def test_downtime_wide_table_is_parsed_past_the_banner_row():
    wide = T["line_downtime_wide"]
    assert wide.shape == (38, 12) and list(wide.columns) == list(range(1, 13)) and wide.index.is_unique
    assert wide.loc[422111, 2] == 60 and wide.loc[422111, 7] == 15


def test_long_format_has_one_row_per_recorded_batch_factor_and_keeps_totals():
    long = downtime_long(T["line_downtime_wide"], T["downtime_factors"])
    assert not long.duplicated(["batch", "factor"]).any() and long["downtime_min"].notna().all()
    assert len(long) == int(T["line_downtime_wide"].notna().sum().sum()) == 61
    assert long["downtime_min"].sum() == T["line_downtime_wide"].sum().sum() == 1388
    assert set(long["operator_error"]) <= {"Yes", "No"}


def test_blank_downtime_means_zero_and_matches_zero_excess_batches():
    zero_excess = set(B.loc[B["excess_min"] == 0, "batch"])
    assert zero_excess == {422116, 422132, 422136}
    assert (B.loc[B["batch"].isin(zero_excess), "downtime_recorded_min"] == 0).all()


def test_recorded_downtime_reconciles_with_excess_time():
    assert (B["downtime_minus_excess"] == 0).all()


def test_operator_error_downtime_uses_the_factor_table_not_a_guess():
    long = downtime_long(T["line_downtime_wide"], T["downtime_factors"])
    assert B["operator_error_downtime_min"].sum() == long.loc[long["operator_error"] == "Yes", "downtime_min"].sum() == 776


def test_no_missing_values_in_any_model_input():
    cols = {c for fs in FEATURE_SETS.values() for c in fs["num"] + fs["cat"]}
    assert not B[sorted(cols) + [TARGET]].isna().any().any()


def test_features_contain_no_post_batch_information():
    forbidden = {"end_time", "duration_min", "excess_min", "efficiency_pct", "downtime_recorded_min", "operator_error_downtime_min", "downtime_events", "downtime_minus_excess", "batch"}
    for name, fs in FEATURE_SETS.items():
        assert not forbidden & set(fs["num"] + fs["cat"]), name


def test_history_features_only_look_backwards():
    first = B.iloc[0]
    assert first["prev_batch_excess_min"] == 0 and first["changeover"] == 1 and first["run_position"] == 1
    assert B.loc[1, "prev_batch_excess_min"] == B.loc[0, "excess_min"]
    assert B.loc[B["batch"] == 422144, "changeover"].iloc[0] == 1          # first CO-2L batch after RB-600


def test_quality_checks_run_and_flag_the_known_date_inconsistency():
    qc = quality_checks(T, B).set_index("check")
    assert qc.loc["Recorded downtime reconciles with excess time", "passed"]
    assert not qc.loc["Date field consistent with start time chain", "passed"] and "422148" in qc.loc["Date field consistent with start time chain", "detail"]
