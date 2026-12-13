BIRE OS CH70 PRE-EXECUTION BIL STAGING ONLY

BIL_STAGED_OBSERVATIONS.csv is a proposed canonical file, NOT approved inference input.
Its timestamp is measurement/event time. reported_time_utc is availability time.
WARNING: The full BIL input CSV has ALL observations, including a late PG70-C report.
Feeding the whole CSV into a stepwise or retrospective model without as-of gating
would leak an observation into decisions before it became available.
Before execution, prove the consumer preserves oxygen_support_lpm,
reported_time_utc, observation_context and missing SpO2 values.
If an existing consumer drops these or cannot enforce availability gating: HOLD.
Never join, open, or pass oracle_development_only.json to the inference interface.
No BIRE functions were called. NO adversarial run or score was produced.
Original Chapter 69 frozen manifest and Chapter 70 candidate were not modified.
