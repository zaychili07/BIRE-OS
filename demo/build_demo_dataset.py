"""Build the BIRE OS Streamlit demo dataset.

Reproduces the BIRE OS 3.0.0 Playground chain (Chapters 3-45) end to end on
synthetic data only, and writes compact files for the demo app.

    1. Training cohort: 500 clean synthetic stays (seed 42, as in the Playground).
    2. Demo cohort: 150 NEW synthetic stays (different seed), made messy with
       BIRE's own stress generator (missing values, dropouts, sensor noise,
       typos, contradictions, false recoveries). BIRE never trains on these.
    3. Cycle 1 (validate, dedupe, align to 5 min, impute, features) on both.
    4. XGBoost trained on the training cohort, scored on the demo cohort.
    5. BMS modes/thresholds -> IBPIP -> IBPIP-GSS -> GSS velocity escalation ->
       BMS-aware episodes -> BIRE-FI score -> episode timing/intelligence/tier ->
       WATCH override -> acuity tiers -> decision output -> MONITOR ->
       re-escalation -> CRITICAL -> BIRE-FI forecasting -> escalation bridge ->
       confidence & uncertainty.
    6. Patient context (age, sex, condition profile) from the Chapter 53 world.

No real patient data is used anywhere. Run from the repo root:
    python demo/build_demo_dataset.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
OUT = ROOT / "demo" / "data"
WORK = ROOT / "demo" / "_work"          # intermediate CSVs, git-ignored
OUT.mkdir(parents=True, exist_ok=True)
WORK.mkdir(parents=True, exist_ok=True)

N_TRAIN, N_DEMO = 500, 150
TRAIN_SEED, DEMO_SEED = 42, 2027
T0 = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


from bire.data.synthetic_icu_generator import generate_synthetic_icu_data  # noqa: E402
from bire.data.incomplete_messy_stress_data_generator import (  # noqa: E402
    generate_incomplete_messy_stress_data,
)
from bire.pipeline.main_pipeline import run_cycle1  # noqa: E402
from bire.data.labeling import add_event_and_target_labels  # noqa: E402
from bire.pipeline.modeling_pipeline import patient_level_split, run_xgb_modeling  # noqa: E402
from bire.evaluation.alerts import (  # noqa: E402
    assign_bms_modes_per_patient,
    apply_bms_thresholds,
    apply_ibpip_gss_logic,
    apply_gss_velocity_escalation,
)
from bire.intelligence.ibpip import add_ibpip_features  # noqa: E402
from bire.evaluation.episodes import prepare_episode_dataframe, build_bms_aware_episodes  # noqa: E402
from bire.intelligence.bire_fi import compute_bire_fi_score, add_bire_fi_forecasting_layer  # noqa: E402
from bire.evaluation.timing import (  # noqa: E402
    evaluate_episode_timing,
    assign_episode_intelligence_type,
    assign_episode_tier,
)
from bire.intelligence.watch_override import WatchOverrideConfig, apply_watch_safety_override  # noqa: E402
from bire.output.decision_output import build_bire_output  # noqa: E402
from bire.evaluation.monitor import (  # noqa: E402
    compute_monitor_states,
    apply_re_escalation_logic,
    apply_critical_logic,
)
from bire.intelligence.escalation_bridge import add_forecast_escalation_bridge  # noqa: E402
from bire.intelligence.confidence import (  # noqa: E402
    add_prediction_stability_features,
    add_evidence_quality_features,
    add_bire_confidence_scores,
    add_confidence_stress_factors,
    add_weighted_confidence_stress,
    add_post_event_confidence_context,
)

LOOKAHEAD_STEPS = 12  # 60 minutes at 5-minute resolution
STAY_META_COLS = ["care_mode", "deterioration_mode", "is_deteriorating",
                  "deterioration_start_step", "event_anchor_step"]

# ---------------------------------------------------------------- 1-2. data
def cached(name, make):
    path = WORK / f"{name}.parquet"
    if path.exists():
        log(f"Using cached {name}")
        return pd.read_parquet(path)
    frame = make()
    frame.to_parquet(path, index=False)
    return frame


log("Generating training cohort ...")
train_raw = cached("train_generated", lambda: generate_synthetic_icu_data(
    n_patients=N_TRAIN, random_state=TRAIN_SEED))

log("Generating demo cohort ...")
demo_clean = cached("demo_generated", lambda: generate_synthetic_icu_data(
    n_patients=N_DEMO, random_state=DEMO_SEED, start_time="2026-03-02 06:00:00"))
demo_clean["patient_id"] = demo_clean["patient_id"].str.replace("P", "D", n=1)  # D00001.. never collide

stay_meta = demo_clean.groupby("patient_id")[STAY_META_COLS].first().reset_index()

log("Applying BIRE messiness to the demo cohort ...")
demo_messy = generate_incomplete_messy_stress_data(
    demo_clean, missing_rate=0.10, dropout_rate=0.06, typo_rate=0.015,
    contradiction_rate=0.04, recovery_rate=0.06, random_state=DEMO_SEED,
)
messy_flag_cols = [c for c in demo_messy.columns if c.startswith("messy_")]

# raw vitals the hospital "recorded" (what BIRE actually sees)
SIG = ["heart_rate", "resp_rate", "spo2", "temperature", "sbp", "dbp"]
demo_messy[["patient_id", "timestamp"] + SIG + messy_flag_cols].to_parquet(
    OUT / "demo_raw_vitals.parquet", index=False)
demo_clean[["patient_id", "timestamp"] + SIG + ["event_now"]].rename(
    columns={s: f"true_{s}" for s in SIG} | {"event_now": "true_event_now"}
).to_parquet(OUT / "demo_true_vitals.parquet", index=False)

# --------------------------------------------------------------- 3. cycle 1
def cycle1(raw: pd.DataFrame, name: str) -> pd.DataFrame:
    path = WORK / f"{name}_raw.csv"
    raw[["patient_id", "timestamp"] + SIG].to_csv(path, index=False)
    df = run_cycle1(input_path=str(path))
    return add_event_and_target_labels(df, lookahead_steps=LOOKAHEAD_STEPS)


log("Cycle 1: training cohort ...")
train_c1 = cached("train_cycle1", lambda: cycle1(train_raw, "train"))
log("Cycle 1: demo cohort ...")
demo_c1 = cached("demo_cycle1", lambda: cycle1(demo_messy, "demo"))

# Ground truth comes from the CLEAN vitals: noise/typos in the messy record must
# not create fake "events". The messy-derived flag is kept for display only.
truth = demo_clean[["patient_id", "timestamp", "event_now", "target"]].copy()
truth["timestamp"] = pd.to_datetime(truth["timestamp"])
demo_c1["timestamp"] = pd.to_datetime(demo_c1["timestamp"])
demo_c1 = (demo_c1.rename(columns={"event_now": "recorded_event_flag",
                                   "target": "recorded_target_flag"})
           .merge(truth, on=["patient_id", "timestamp"], how="left"))
unmatched = int(demo_c1["event_now"].isna().sum())
demo_c1[["event_now", "target"]] = demo_c1[["event_now", "target"]].fillna(0).astype(int)
# Deterioration onset for timing evaluation: the first time the event criteria hold
# for 3 consecutive 5-minute readings (15 min sustained) on the clean vitals. A single
# borderline reading (e.g. SBP 89.7 once) is not counted as onset.
SUSTAIN = 3
demo_c1 = demo_c1.sort_values(["patient_id", "timestamp"]).reset_index(drop=True)
_run = (demo_c1.groupby("patient_id")["event_now"]
        .transform(lambda s: s[::-1].rolling(SUSTAIN, min_periods=SUSTAIN).min()[::-1])
        .fillna(0).astype(int))
demo_c1["sustained_event_start"] = _run
log(f"Truth labels attached (unmatched aligned rows: {unmatched}); "
    f"true event rate {demo_c1['event_now'].mean():.3f}, "
    f"recorded-flag rate {demo_c1['recorded_event_flag'].mean():.3f}")

exclude = {"patient_id", "timestamp", "event_now", "target", "sustained_event_start",
           "recorded_event_flag", "recorded_target_flag"}
feature_cols = [c for c in train_c1.columns
                if c not in exclude and pd.api.types.is_numeric_dtype(train_c1[c])]
log(f"{len(feature_cols)} model features")

# ------------------------------------------------------------- 4. modeling
tr_df, va_df = patient_level_split(train_c1, test_size=0.2, random_state=42)
pos, neg = int((tr_df["target"] == 1).sum()), int((tr_df["target"] == 0).sum())
xgb_model, imputer, results_df, _, _ = run_xgb_modeling(
    X_train=tr_df[feature_cols], y_train=tr_df["target"],
    X_val=va_df[feature_cols], y_val=va_df["target"],
    X_test=demo_c1[feature_cols], y_test=demo_c1["target"],
    scale_pos_weight=neg / pos if pos else 1.0,
)
log("Model results:\n" + results_df.to_string())

df = demo_c1.copy()
df["pred_proba"] = xgb_model.predict_proba(
    pd.DataFrame(imputer.transform(df[feature_cols]), columns=feature_cols))[:, 1]
df["risk_band"] = pd.cut(df["pred_proba"], [-np.inf, 0.30, 0.60, np.inf],
                         labels=["low", "moderate", "high"]).astype(str)

# -------------------------------------------------------- 5. BIRE layers
log("BMS modes + thresholds ...")
df = assign_bms_modes_per_patient(df, patient_col="patient_id", risk_col="pred_proba",
                                  event_col="event_now", output_col="bms_mode")
df = apply_bms_thresholds(df, risk_col="pred_proba", mode_col="bms_mode",
                          output_alert_col="bms_alert")
log("IBPIP + IBPIP-GSS ...")
df = add_ibpip_features(df, mode_col="bms_mode")
df = apply_ibpip_gss_logic(df)
log("GSS velocity escalation ...")
df = apply_gss_velocity_escalation(df, threshold=3)
df["final_alert_with_velocity"] = df["final_ibpip_alert"].astype(bool) | df["gss_ve_override"].astype(bool)

log("Episodes ...")
df = prepare_episode_dataframe(df, patient_col="patient_id", time_col="timestamp",
                               alert_col="final_alert_with_velocity")
df = build_bms_aware_episodes(df, bms_mode_col="bms_mode", default_cooldown=12)
df = compute_bire_fi_score(df, risk_col="pred_proba", ibpip_col="ibpip_score",
                           output_col="bire_fi_score")
timeline = df.copy()  # every 5-minute row
log("Episode timing / intelligence / tier (one row per alert episode) ...")
df = evaluate_episode_timing(df, patient_col="patient_id", time_col="timestamp",
                             episode_alert_col="episode_alert", event_col="sustained_event_start",
                             horizon_minutes=60)
df = assign_episode_intelligence_type(df, timing_col="timing_category",
                                      output_col="episode_intelligence_type")
df = assign_episode_tier(df, intelligence_col="episode_intelligence_type",
                         output_col="episode_tier")
log("WATCH override + acuity ...")
df = apply_watch_safety_override(df, config=WatchOverrideConfig(
    watch_gate_threshold=0.42, bire_fi_override_threshold=0.45,
    ibpip_score_override_threshold=2.5, ibpip_abnormal_signal_threshold=3,
    require_evidence_for_gss_ve=True))
pred = df["timing_category"] == "true_predictive_episode"
df["episode_tier_acuity"] = df["episode_tier_final"]
df.loc[pred & df["episode_tier_acuity"].isin(["ESCALATE", "URGENT"]), "episode_tier_acuity"] = "WATCH"
df.loc[pred & df["bire_fi_score"].between(0.55, 0.80, inclusive="left"), "episode_tier_acuity"] = "ESCALATE"
df.loc[pred & (df["bire_fi_score"] >= 0.80), "episode_tier_acuity"] = "URGENT"

log("Decision output -> MONITOR -> re-escalation -> CRITICAL ...")
df = build_bire_output(df)
df = compute_monitor_states(df)
df = apply_re_escalation_logic(df)
df = apply_critical_logic(df)
log("BIRE-FI forecasting + escalation bridge ...")
df = add_bire_fi_forecasting_layer(df, patient_col="patient_id", time_col="timestamp",
                                   risk_col="pred_proba", window=6)
df = add_forecast_escalation_bridge(df)
log("Confidence & uncertainty ...")
df = add_prediction_stability_features(df, risk_col="risk_rolling_mean_6")
df = add_evidence_quality_features(df)
df = add_bire_confidence_scores(df)
df = add_confidence_stress_factors(df)
df = add_weighted_confidence_stress(df, weights={
    "horizon_stress": 0.40, "volatility_stress": 0.25,
    "acceleration_stress": 0.25, "evidence_stress": 0.10}, power=1.0)
df = add_post_event_confidence_context(df, state_col="bire_final_tier",
                                       confidence_band_col="weighted_confidence_band")

# --------------------------------------------------- 6. patient context
log("Chapter 53 patient profiles ...")
try:
    from bire.synthetic.patients import generate_patient_master_table
    people = generate_patient_master_table(n_patients=N_DEMO, random_seed=DEMO_SEED)
except Exception as exc:  # fall back to the orchestrator if the helper differs
    log(f"generate_patients unavailable ({type(exc).__name__}: {exc}); using orchestrator")
    from bire.synthetic.orchestrator import build_synthetic_healthcare_world
    people = build_synthetic_healthcare_world(n_patients=N_DEMO, random_seed=DEMO_SEED,
                                              export_world=False)["patients"]
keep = [c for c in ["age", "sex", "condition_profile"] if c in people.columns]
people = people[keep].head(N_DEMO).reset_index(drop=True)
people.insert(0, "patient_id", sorted(df["patient_id"].unique()))
patients = stay_meta.merge(people, on="patient_id", how="left")

# ------------------------------------------------------------- 7. write
messy_flags = demo_messy[["patient_id", "timestamp"] + messy_flag_cols].copy()
messy_flags["timestamp"] = pd.to_datetime(messy_flags["timestamp"])
timeline["timestamp"] = pd.to_datetime(timeline["timestamp"])
timeline = timeline.merge(messy_flags, on=["patient_id", "timestamp"], how="left")

TIMELINE_COLS = (["patient_id", "timestamp"] + SIG +
                 ["event_now", "sustained_event_start", "target", "recorded_event_flag", "pred_proba", "risk_band",
                  "bms_mode", "bms_threshold", "bms_alert", "ibpip_state", "ibpip_score",
                  "ibpip_n_abnormal_signals", "ibpip_override_reason", "final_ibpip_alert",
                  "gss_ve_override", "gss_ve_reason", "final_alert_with_velocity",
                  "episode_alert", "alert_episode_id", "alert_episode_active",
                  "bire_fi_score"] + messy_flag_cols)
EPISODE_COLS = ["patient_id", "timestamp", "alert_episode_id", "bms_mode", "pred_proba",
                "ibpip_state", "ibpip_score", "ibpip_n_abnormal_signals", "gss_ve_override",
                "bire_fi_score", "event_time", "lead_time_min", "timing_category",
                "episode_intelligence_type", "episode_tier", "episode_tier_final",
                "episode_tier_acuity", "watch_safety_override", "watch_override_reason",
                "bire_final_tier", "bire_state", "bire_timing", "bire_decision_reason",
                "monitor_state", "re_escalate_flag", "critical_flag",
                "bire_fi_trajectory_state", "risk_velocity", "forecast_escalation_signal",
                "forecast_escalation_reason", "forecast_escalation_confidence",
                "confidence_score", "uncertainty_score", "confidence_band", "uncertainty_band",
                "weighted_confidence_band", "post_event_confidence_context",
                "evidence_completeness_score", "missing_signal_count"]
missing = {"timeline": sorted(set(TIMELINE_COLS) - set(timeline.columns)),
           "episodes": sorted(set(EPISODE_COLS) - set(df.columns))}
timeline[[c for c in TIMELINE_COLS if c in timeline.columns]].to_parquet(
    OUT / "demo_timeline.parquet", index=False)
df[[c for c in EPISODE_COLS if c in df.columns]].to_parquet(
    OUT / "demo_episodes.parquet", index=False)
patients.to_csv(OUT / "demo_patients.csv", index=False)
pd.Series(sorted(df.columns)).to_csv(WORK / "episode_columns.csv", index=False)
pd.Series(sorted(timeline.columns)).to_csv(WORK / "timeline_columns.csv", index=False)

meta = {
    "bire_version": "3.0.0 (bire-next)",
    "train_stays": N_TRAIN, "demo_stays": N_DEMO,
    "train_seed": TRAIN_SEED, "demo_seed": DEMO_SEED,
    "timeline_rows": int(len(timeline)), "episodes": int(len(df)),
    "model_features": len(feature_cols),
    "true_event_rows": int(timeline["event_now"].sum()),
    "stays_with_true_event": int(timeline.groupby("patient_id")["event_now"].max().sum()),
    "stays_with_sustained_deterioration": int(timeline.groupby("patient_id")["sustained_event_start"].max().sum()),
    "onset_definition": "event criteria met for 3 consecutive 5-min readings on clean vitals",
    "app_columns_missing": missing,
    "model_results": json.loads(results_df.to_json(orient="records")),
    "real_patient_data": False,
}
(OUT / "demo_meta.json").write_text(json.dumps(meta, indent=2, default=str))
log(f"Done. timeline {len(timeline):,} rows / {timeline['patient_id'].nunique()} stays; "
    f"{len(df)} episodes. Missing cols: {missing}")
