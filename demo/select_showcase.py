"""Pick the showcase stays for the Streamlit demo and write cohort metrics.

Run after build_demo_dataset.py:  python demo/select_showcase.py
"""
import json
from pathlib import Path

import pandas as pd

DATA = Path(__file__).resolve().parent / "data"
tl = pd.read_parquet(DATA / "demo_timeline.parquet")
ep = pd.read_parquet(DATA / "demo_episodes.parquet")
pt = pd.read_csv(DATA / "demo_patients.csv")

SHOWCASE = [
    ("D00010", "Early catch", "ESCALATE 25 min before septic shock, with no noise alerts earlier in the stay."),
    ("D00148", "Early catch", "URGENT 25 min before respiratory failure in an ICU patient."),
    ("D00139", "Catch through messy data", "URGENT 45 min before septic shock, while other alerts in the same stay were held back for incomplete evidence."),
    ("D00135", "Re-escalation", "A multimorbid ICU patient flagged 60 min ahead; BIRE stepped down to MONITOR, then re-escalated."),
    ("D00092", "False alarm suppressed", "A stable walk-in patient whose raw risk hit 0.99; both episodes were suppressed and no event followed."),
    ("D00014", "Messy record, stayed quiet", "79% of rows carry data problems; one suppressed episode and no event."),
    ("D00100", "Honest miss", "Hypotensive shock with no alert beforehand; BIRE only reached MONITOR after the event began."),
    ("D00029", "Honest limitation: alert noise", "A stable inpatient with 9 WATCH episodes in 26 hours and no event."),
]
show = pd.DataFrame(SHOWCASE, columns=["patient_id", "role", "story"]).merge(pt, on="patient_id")
show.to_csv(DATA / "demo_showcase.csv", index=False)

HIGH = ["ESCALATE", "URGENT", "RE-ESCALATE", "MONITOR"]
stay_event = tl.groupby("patient_id")["event_now"].max()
ep["stay_event"] = ep["patient_id"].map(stay_event)
high = ep[ep["bire_final_tier"].isin(HIGH)]
pred = ep[ep["timing_category"] == "true_predictive_episode"]
noevent = ep[ep["stay_event"] == 0]
metrics = {
    "stays": int(stay_event.size),
    "stays_with_event": int(stay_event.sum()),
    "episodes": int(len(ep)),
    "high_tier_episodes": int(len(high)),
    "high_tier_on_event_stays_pct": round(100 * high["stay_event"].mean(), 1),
    "event_stays_reaching_high_tier": int(high.loc[high["stay_event"] == 1, "patient_id"].nunique()),
    "event_stays_with_alert_within_60min_before": int(pred["patient_id"].nunique()),
    "median_lead_min_within_60": float(pred.groupby("patient_id")["lead_time_min"].max().median()),
    "no_event_stays_with_any_episode": int(noevent["patient_id"].nunique()),
    "no_event_episodes_suppressed_pct": round(100 * (noevent["bire_final_tier"] == "SUPPRESSED_WATCH").mean(), 1),
    "row_alert_to_episode_reduction_pct": round(
        100 * (1 - len(ep) / max(int(tl["final_alert_with_velocity"].sum()), 1)), 1),
}
(DATA / "demo_metrics.json").write_text(json.dumps(metrics, indent=2))
print(show[["patient_id", "role", "care_mode", "deterioration_mode", "age", "sex", "condition_profile"]].to_string(index=False))
print(json.dumps(metrics, indent=2))
