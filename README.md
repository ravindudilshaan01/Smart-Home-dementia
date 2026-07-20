# Digital Guardian

Digital Guardian detects personalised behavioural deviations and safety-related
patterns associated with dementia care using ambient smart-home sensor data.

This research analyses changes in an individual's routine. It does not diagnose
or predict dementia, report clinical detection accuracy, or confirm that a
specific event represents wandering or meal skipping.

## Project status

The original exploratory notebook is frozen at
`notebooks/archive/casas_data_exploration_v0.ipynb`. Reproducible experiments
will be developed in the numbered notebooks and the `digital_guardian` package.

## Layout

- `data/`: raw, interim, processed, and external data (not committed)
- `notebooks/`: one notebook per experimental stage
- `src/digital_guardian/`: reusable pipeline code
- `tests/`: unit tests for data and feature semantics
- `configs/experiment.yaml`: experiment configuration
- `artifacts/`: generated models, metrics, and figures

## Setup

```powershell
python -m pip install -r requirements.txt
$env:PYTHONPATH = "src"
python run_experiment.py --config configs/experiment.yaml
```

Kaggle credentials belong in `.env` and must never be committed.

## Reproducible data pipeline

With `aruba.csv`, `cairo.csv`, and `milan.csv` in `data/raw`:

```powershell
$env:PYTHONPATH = "src"
python run_data_audit.py
python run_feature_engineering.py
python run_activity_validation.py
python run_stage6_evidence.py
python run_multilabel_experiment.py
```

The audit produces cleaned Parquet files and measured quality tables. Feature
engineering produces five-minute room episodes, room-change transitions, daily
routine proxies, and prior-only longitudinal context. Cairo and Milan remain
external-analysis datasets unless a later validation experiment explicitly
evaluates on them.

## Evidence levels

1. Official CASAS annotations evaluate whether routine proxies overlap known
   activities.
2. Controlled feature perturbations evaluate response to known synthetic
   changes while retaining real resident-day context.
3. Raw event-level hardware scenarios remain future work.

## Multi-day persistence and simulator

Generate canonical daily probabilities, temporal persistence features, and the
controlled temporal evaluation:

```bash
python run_persistence_experiment.py
python run_persistence_figures.py
```

Run the multi-day demonstration:

```bash
streamlit run streamlit_app.py
```

The app animates resident movement on a Plotly floor plan. Virtual PIR, stove,
and entrance sensors generate event rows that pass through the project episode,
feature, saved-model, and persistence code. Generate the reproducible demo
artifacts with `python run_virtual_home_demo.py`.

Use **Run 5-Day Nocturnal Pattern Demo** to automatically replay the progression
Normal → Isolated → Normal → Emerging → Persistent with a color-coded status
card and rolling five-day timeline.

The trained models identify daily operational deviations. The temporal
persistence layer determines whether those daily deviations form a repeated
dementia-relevant behavioural concern. Neither layer diagnoses dementia.

The controlled dataset uses `real_normal` as a required experiment source name,
but marks those rows `unchanged_reference_not_clinically_confirmed`. Controlled
results are not clinical ground truth or dementia-detection performance.
