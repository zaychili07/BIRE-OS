"""BIRE OS research demo (Streamlit).

Run locally:  streamlit run demo/app.py
All patients are synthetic. Data is produced by demo/build_demo_dataset.py.
"""
import json
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

DATA = Path(__file__).resolve().parent / "data"

st.set_page_config(page_title="BIRE OS · Research Demo", page_icon="🩺", layout="wide")

# Tier colours follow a fixed status scale; shape repeats the tier so colour never stands alone.
TIERS = ["URGENT", "RE-ESCALATE", "ESCALATE", "MONITOR", "WATCH", "SUPPRESSED_WATCH"]
TIER_COLORS = ["#dc3c3d", "#6a4ce2", "#f18a59", "#f2a600", "#257de0", "#9c9c9c"]
TIER_SHAPES = ["triangle-up", "diamond", "square", "cross", "circle", "circle"]
TIER_TEXT = {
    "URGENT": "Act now: high forecast risk inside the 60-minute window",
    "RE-ESCALATE": "Was being monitored, now worsening again",
    "ESCALATE": "Raise attention: moderate-to-high forecast risk inside 60 minutes",
    "MONITOR": "Deterioration already under way; track the trajectory",
    "WATCH": "Early instability; keep an eye on it",
    "SUPPRESSED_WATCH": "Alert held back (low forecast risk or incomplete evidence)",
}
VITALS = {
    "heart_rate": "Heart rate (bpm)", "resp_rate": "Resp. rate (/min)", "spo2": "SpO₂ (%)",
    "temperature": "Temperature (°C)", "sbp": "Systolic BP (mmHg)", "dbp": "Diastolic BP (mmHg)",
}
CARE = {"icu": "ICU", "er": "Emergency dept.", "inpatient": "Inpatient ward", "walk_in": "Walk-in clinic"}


@st.cache_data
def load():
    timeline = pd.read_parquet(DATA / "demo_timeline.parquet")
    episodes = pd.read_parquet(DATA / "demo_episodes.parquet")
    raw = pd.read_parquet(DATA / "demo_raw_vitals.parquet")
    true = pd.read_parquet(DATA / "demo_true_vitals.parquet")
    patients = pd.read_csv(DATA / "demo_patients.csv")
    showcase = pd.read_csv(DATA / "demo_showcase.csv")
    metrics = json.loads((DATA / "demo_metrics.json").read_text())
    meta = json.loads((DATA / "demo_meta.json").read_text())
    for df in (timeline, episodes, raw, true):
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    start = timeline.groupby("patient_id")["timestamp"].min()
    for df in (timeline, episodes, raw, true):
        df["hours"] = (df["timestamp"] - df["patient_id"].map(start)).dt.total_seconds() / 3600
    return timeline, episodes, raw, true, patients, showcase, metrics, meta


timeline, episodes, raw, true, patients, showcase, metrics, meta = load()
stay_event = timeline.groupby("patient_id")["sustained_event_start"].max()

# ------------------------------------------------------------------ header
st.title("BIRE OS — Bio-Intelligence Risk Engine")
st.caption(
    "Research demo · BIRE OS 3.0.0 · every patient here is **synthetic**. "
    "This is a research prototype, not a medical device, and must not be used for clinical decisions."
)

tab_patient, tab_cohort, tab_how = st.tabs(["Patient walkthrough", "Cohort results", "How BIRE works"])

# ------------------------------------------------------- patient walkthrough
with tab_patient:
    left, right = st.columns([1, 3], gap="large")
    with left:
        scope = st.radio("Patients", ["Showcase cases", "All 150 stays"], horizontal=True)
        if scope == "Showcase cases":
            labels = {r.patient_id: f"{r.patient_id} · {r.role}" for r in showcase.itertuples()}
        else:
            labels = {
                pid: f"{pid} · {'event' if stay_event[pid] else 'no event'}"
                for pid in sorted(timeline["patient_id"].unique())
            }
        choice = st.selectbox("Stay", list(labels.values()))
        pid = choice.split(" · ")[0]
        p = patients.set_index("patient_id").loc[pid]
        st.markdown(
            f"**{p['age']}-year-old {'woman' if p['sex'] == 'F' else 'man'}**  \n"
            f"Setting: {CARE.get(p['care_mode'], p['care_mode'])}  \n"
            f"Background: {p['condition_profile'].replace('_', ' ')}  \n"
            f"Scenario: {p['deterioration_mode'].replace('_', ' ')}"
        )
        if pid in set(showcase["patient_id"]):
            row = showcase.set_index("patient_id").loc[pid]
            st.info(f"**{row['role']}**  \n{row['story']}")
        show_true = st.toggle("Overlay the clean (true) vitals", value=True,
                              help="BIRE only ever sees the recorded, messy values.")

    tl = timeline[timeline["patient_id"] == pid]
    ep = episodes[episodes["patient_id"] == pid].copy()
    onset = tl.loc[tl["sustained_event_start"] == 1, "hours"]
    onset_h = float(onset.min()) if len(onset) else None

    with right:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Stay length", f"{tl['hours'].max() + 5 / 60:.1f} h")
        c2.metric("Deterioration", f"at {onset_h:.1f} h" if onset_h is not None else "none")
        c3.metric("Alert episodes", len(ep))
        c4.metric("Rows with data problems", f"{100 * tl['messy_data_flag'].mean():.0f}%")

        # risk line + episode markers (one y-axis: probability)
        base = alt.Chart(tl).encode(x=alt.X("hours:Q", title="Hours since admission"))
        risk = base.mark_line(strokeWidth=2, color="#191919", opacity=0.75).encode(
            y=alt.Y("pred_proba:Q", title="Forecast risk (next 60 min)", scale=alt.Scale(domain=[0, 1])),
            tooltip=[alt.Tooltip("timestamp:T", title="Time", format="%b %d %H:%M"),
                     alt.Tooltip("pred_proba:Q", title="Risk", format=".2f"),
                     alt.Tooltip("bms_mode:N", title="BMS mode")],
        )
        layers = [risk]
        if len(ep):
            ep["tier_label"] = ep["bire_final_tier"].map(TIER_TEXT)
            ep["lead"] = ep["lead_time_min"].map(lambda v: "" if pd.isna(v) else f"{v:+.0f} min vs. onset")
            layers.append(alt.Chart(ep).mark_point(size=160, filled=True, stroke="white", strokeWidth=2).encode(
                x="hours:Q", y="pred_proba:Q",
                color=alt.Color("bire_final_tier:N", title="BIRE tier",
                                scale=alt.Scale(domain=TIERS, range=TIER_COLORS)),
                shape=alt.Shape("bire_final_tier:N", title="BIRE tier",
                                scale=alt.Scale(domain=TIERS, range=TIER_SHAPES)),
                tooltip=[alt.Tooltip("timestamp:T", title="Episode start", format="%b %d %H:%M"),
                         alt.Tooltip("bire_final_tier:N", title="Tier"),
                         alt.Tooltip("tier_label:N", title="Meaning"),
                         alt.Tooltip("lead:N", title="Timing"),
                         alt.Tooltip("bire_decision_reason:N", title="Why"),
                         alt.Tooltip("confidence_band:N", title="Confidence")],
            ))
        if onset_h is not None:
            layers.append(alt.Chart(pd.DataFrame({"hours": [onset_h]})).mark_rule(
                color="#dc3c3d", strokeDash=[6, 4], strokeWidth=2).encode(
                x="hours:Q", tooltip=[alt.Tooltip("hours:Q", title="Deterioration onset (h)", format=".2f")]))
        st.altair_chart(alt.layer(*layers).properties(height=300).interactive(bind_y=False),
                        width="stretch")
        st.caption("Line: BIRE's forecast risk. Markers: alert episodes, coloured and shaped by tier. "
                   "Dashed red line: when deterioration began (event criteria held for 15 minutes on the clean "
                   "vitals). Hover for details.")

        # vitals small multiples: recorded vs true
        rec = raw[raw["patient_id"] == pid].melt(["patient_id", "timestamp", "hours"], list(VITALS),
                                                 var_name="vital", value_name="value")
        rec["source"] = "Recorded (what BIRE sees)"
        frames = [rec]
        if show_true:
            tv = true[true["patient_id"] == pid].rename(columns={f"true_{k}": k for k in VITALS})
            tv = tv.melt(["patient_id", "timestamp", "hours"], list(VITALS), var_name="vital", value_name="value")
            tv["source"] = "True (clean)"
            frames.append(tv)
        vit = pd.concat(frames, ignore_index=True)
        # Axis range comes from the clean values so typo spikes (e.g. SBP 1,000) don't flatten the trace;
        # values outside it are clipped at the plot edge and counted in the caption.
        clean_ref = true[true["patient_id"] == pid]
        panels, n_clipped = [], 0
        for key, title in VITALS.items():
            ref = clean_ref[f"true_{key}"]
            pad = max((ref.max() - ref.min()) * 0.25, 2)
            lo, hi = ref.min() - pad, ref.max() + pad
            sub = vit[vit["vital"] == key]
            n_clipped += int(((sub["value"] < lo) | (sub["value"] > hi)).sum())
            panels.append(alt.Chart(sub, title=title).mark_line(strokeWidth=1.5, clip=True).encode(
                x=alt.X("hours:Q", title="Hours since admission"),
                y=alt.Y("value:Q", title=None, scale=alt.Scale(domain=[lo, hi], zero=False)),
                color=alt.Color("source:N", title=None,
                                scale=alt.Scale(domain=["Recorded (what BIRE sees)", "True (clean)"],
                                                range=["#257de0", "#9c9c9c"]),
                                legend=alt.Legend(orient="top")),
                tooltip=[alt.Tooltip("source:N"), alt.Tooltip("hours:Q", format=".2f"),
                         alt.Tooltip("value:Q", format=".1f")],
            ).properties(height=130, width=280))
        vit_chart = alt.vconcat(alt.hconcat(*panels[:3]), alt.hconcat(*panels[3:]))
        st.altair_chart(vit_chart, width="stretch")
        st.caption("Gaps, spikes and flat lines in the blue trace come from BIRE's own messiness generator "
                   "(missing values, sensor dropouts, typos, contradictory readings, false recoveries). "
                   f"{n_clipped} recorded values fall outside the plotted range (mostly typos) and are clipped.")

        st.subheader("Alert episodes and BIRE's reasoning")
        if len(ep):
            table = ep[["timestamp", "bire_final_tier", "timing_category", "lead_time_min",
                        "bire_decision_reason", "confidence_band", "pred_proba"]].rename(columns={
                "timestamp": "Start", "bire_final_tier": "Tier", "timing_category": "Timing",
                "lead_time_min": "Minutes before onset", "bire_decision_reason": "Reason",
                "confidence_band": "Confidence", "pred_proba": "Risk"})
            table["Timing"] = table["Timing"].str.replace("_", " ")
            st.dataframe(table, hide_index=True, width="stretch",
                         column_config={"Risk": st.column_config.NumberColumn(format="%.2f"),
                                        "Start": st.column_config.DatetimeColumn(format="MMM D HH:mm")})
        else:
            st.write("No alert episodes for this stay.")

# ------------------------------------------------------------ cohort results
with tab_cohort:
    st.markdown(
        f"BIRE's model was trained on **{meta['train_stays']} clean synthetic stays** and then run, unchanged, on "
        f"**{metrics['stays']} new stays it had never seen**, made deliberately messy. "
        f"**{metrics['stays_with_event']}** of them deteriorate."
    )
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("High-tier alerts on stays that deteriorated",
              f"{metrics['high_tier_on_event_stays_pct']:.0f}%",
              help="ESCALATE, URGENT, RE-ESCALATE and MONITOR episodes")
    m2.metric("New alert within 60 min before onset",
              f"{metrics['event_stays_with_alert_within_60min_before']} / {metrics['stays_with_event']}")
    m3.metric("Some alert active in the hour before",
              f"{metrics['event_stays_with_alert_active_last_hour']} / {metrics['stays_with_event']}",
              help="Includes long-running WATCH episodes that opened earlier")
    m4.metric("Row alerts collapsed into episodes", f"−{metrics['row_alert_to_episode_reduction_pct']:.0f}%")

    tier_counts = (episodes.assign(outcome=episodes["patient_id"].map(stay_event)
                                   .map({1: "Stay deteriorated", 0: "Stay stayed stable"}))
                   .groupby(["bire_final_tier", "outcome"]).size().rename("episodes").reset_index())
    bars = alt.Chart(tier_counts).mark_bar(cornerRadiusEnd=4, height=18).encode(
        y=alt.Y("bire_final_tier:N", title=None, sort=TIERS),
        x=alt.X("episodes:Q", title="Alert episodes"),
        color=alt.Color("outcome:N", title=None, scale=alt.Scale(
            domain=["Stay deteriorated", "Stay stayed stable"], range=["#257de0", "#f47230"]),
            legend=alt.Legend(orient="top")),
        yOffset="outcome:N",
        tooltip=["bire_final_tier:N", "outcome:N", "episodes:Q"],
    ).properties(height=320)
    st.altair_chart(bars, width="stretch")
    with st.expander("Table view"):
        st.dataframe(tier_counts.pivot(index="bire_final_tier", columns="outcome", values="episodes")
                     .reindex(TIERS).fillna(0).astype(int), width="stretch")

    st.subheader("Where BIRE is strong, and where it is not yet")
    st.markdown(
        f"""
- **High tiers are trustworthy here.** Every ESCALATE, URGENT, RE-ESCALATE and MONITOR episode
  ({metrics['high_tier_episodes']} in total) fell on a stay that really deteriorated.
- **But they are rare.** Only {metrics['event_stays_with_alert_within_60min_before']} of
  {metrics['stays_with_event']} deteriorations got a fresh alert in the 60 minutes before onset
  (median warning {metrics['median_lead_min_within_60']:.0f} min).
- **The tier is fixed when an episode opens.** In {metrics['event_stays_with_alert_active_last_hour']} of
  {metrics['stays_with_event']} deteriorations an alert *was* active in the final hour, usually a WATCH episode
  that opened hours earlier and never closed. It stays WATCH even when risk reaches 0.99 (see stay D00010).
  Alerts also run for long stretches in stable stays, so an active alert alone is not a catch.
- **WATCH is noisy.** All {metrics['no_event_stays_with_any_episode']} stable stays still raised at least one WATCH;
  only {metrics['no_event_episodes_suppressed_pct']:.0f}% of those were suppressed. Most were restored to WATCH by the
  velocity override, which messy vitals trigger easily.
- **Every stay alerts in its first hour.** It looks like a warm-up effect before BIRE's per-patient baseline
  settles.
"""
    )

# --------------------------------------------------------------- how it works
with tab_how:
    st.markdown(
        """
BIRE turns raw bedside vitals into a small number of explained, tiered alerts. This demo runs the core alerting
chain below; every layer lives in `src/bire`.

1. **Signal intake & Cycle 1**: validates ranges, removes duplicates, aligns every patient to a 5-minute grid,
   imputes gaps and builds rolling features.
2. **Risk model**: XGBoost forecasts the chance of deterioration in the next 60 minutes.
3. **BMS (BIRE Mode Selector)**: assigns each patient a care mode (ICU, ER acuity level, ward…) with its own alert threshold.
4. **IBPIP (Individual Baseline Intelligence)**: compares each patient against their *own* baseline rather
   than population norms.
5. **GSS (Gateway Suppression System) & GSS-VE (Velocity Escalation)**: holds back weak alerts, and escalates
   fast multi-signal changes the threshold alone would miss.
6. **Episodes**: merges consecutive alerts into episodes with a mode-aware cooldown, so one problem yields one
   alert.
7. **BIRE-FI and tiers**: a forecast-intelligence score sets each episode's tier, from SUPPRESSED_WATCH up to
   URGENT.
8. **WATCH safety override**: restores suppressed alerts when there is strong evidence (severe deviation,
   multi-signal change).
9. **MONITOR, RE-ESCALATE, CRITICAL**: after deterioration begins, BIRE tracks the trajectory and re-escalates
   if the patient keeps declining.
10. **Confidence & uncertainty**: rates each decision by how much the horizons agree, how stable the forecast is
    and how complete the evidence is.

**Also part of BIRE OS, not yet shown in this demo:** HVI (Hidden Vitals Intelligence: shock index, pulse
pressure, MAP, oxygenation and cardiorespiratory stress), ATI (Advanced Trajectory Intelligence), TTI
(Therapeutic Trajectory Intelligence), TARI (Trajectory-Aware Recovery Intelligence), LPMR (Longitudinal Patient
Memory Retention), PSR operational queueing and the synthetic healthcare world used for stress testing.

**Deterioration** (ground truth): SpO₂ < 90, systolic BP < 90, HR > 130, RR > 30, or temperature > 39 °C
or < 35 °C on the clean vitals. Onset is the first time this holds for 15 minutes straight (3 readings in a row),
so a single borderline reading doesn't count.
"""
    )
    st.caption(f"Data build: train seed {meta['train_seed']}, demo seed {meta['demo_seed']}, "
               f"{meta['model_features']} model features. Rebuild with `python demo/build_demo_dataset.py`.")
