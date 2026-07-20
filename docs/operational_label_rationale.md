# Operational label rationale

Digital Guardian detects personalised behavioural deviations and safety-related
patterns associated with dementia care using ambient smart-home sensor data.
The labels below are research definitions, not confirmed symptoms or clinical
outcomes.

## Evidence boundary

Longitudinal PIR and door sensing can characterize room visits, transitions,
night-time movement, and routine changes. Published studies support these
measurements as useful behavioural context, but they do not make an individual
sensor rule diagnostic.

Relevant sources:

- [Official CASAS dataset catalog](https://casas.wsu.edu/datasets/index)
- [CASAS legacy annotated dataset](https://doi.org/10.5281/zenodo.17180309)
- [Spatiotemporal daily routines measured with PIR and egress-door sensors](https://pmc.ncbi.nlm.nih.gov/articles/PMC9536445/)
- [Night-time support using room PIR, bed, and exit-door context](https://pmc.ncbi.nlm.nih.gov/articles/PMC8855416/)
- [Longitudinal night-time behaviour and bed exits](https://pubmed.ncbi.nlm.nih.gov/41137623/)
- [Technology-supported measurement of meal-preparation ADLs](https://pmc.ncbi.nlm.nih.gov/articles/PMC11007144/)

## Rules

### Nocturnal routine disruption

- Meaning: an unusually active and spatially complex night relative to the
  resident's first 60 days.
- Proxy: night active minutes above baseline p95 and night transitions above
  p90, plus entrance activity or an unusually long night activity span.
- Persistence: the conjunction itself is intentionally strict; persistence is
  retained as an independent longitudinal feature for later review.
- Exclusion: a sole bedroom–bathroom–bedroom pattern is excluded.

### Sustained reduced activity

- Meaning: a persistent decline in within-home activity relative to recent
  personal routine.
- Proxy: prior seven-day mean active minutes below 75% of the prior 30-day
  mean, with daily longest inactivity above baseline p90.
- Persistence: all three consecutive days must meet the condition.
- Exclusions: insufficient 30-day history cannot receive the label.

### Meal-routine disruption

- Meaning: repeated absence of a resident's usual kitchen-session window.
- Proxy: a meal window must occur on at least half of baseline days to be
  considered usual; its absence must coincide with kitchen duration below
  baseline p25.
- Persistence: at least two of three consecutive days.
- Limitation: a kitchen session does not prove that a meal was prepared or
  eaten.

### Abnormal exit-door activity

- Meaning: unusual entrance-area activity relative to personal baseline.
- Proxy: entrance episodes above baseline p95.
- Persistence: at least two of three days, or a single day above p99.
- Limitation: room-aggregated entrance activity does not confirm a home exit.

### Normal routine

No operational rule above is active. This means “no defined deviation detected,”
not an assessment of health.
