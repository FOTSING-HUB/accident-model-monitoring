# Accident model monitoring

**Can we still trust a machine learning model months after it was trained, and how fast would we know if not?**

A model estimates whether a person involved in a road accident in France is killed or seriously injured (KSI).
It is trained on 2019-2022, then frozen. The project replays 2024 and 2025 month by month, as if the model were
in production, and checks the data, the drift and the performance of each month.

![Overview page of the app](figures/app_overview.png)

**Live app:** https://road-accident-monitoring.streamlit.app (it may need a minute to wake up). To run it locally, see [Commands](#commands).

## Results

| Period | Role | PR-AUC | ROC-AUC | Recall | KSI rate |
|---|---|---|---|---|---|
| 2023 | reference | 0.637 | 0.887 | 0.881 | 18.0% |
| 2024 | simulated production | 0.629 | 0.884 | 0.882 | 18.0% |
| 2025 | simulated production | 0.621 | 0.879 | 0.878 | 18.3% |

- **Slow loss of ranking quality.** Of the 22 months with known outcomes, 15 are green, 5 orange and 2 red.
  The red months are July and August 2025 (ROC-AUC 0.874 and 0.864). The last 2 months still wait for their outcomes.
- **Little drift.** Among the inputs, only the weather variables passed the watch level: road surface (highest PSI 0.41)
  and weather conditions (0.36). The PSI of the model score never passed 0.01.
  In the two red months, no input drifted: drift checks alone would have missed the problem.
- **Fewer, more useful alerts.** With my first rules, 16 of the 22 months were red. The second version keeps the same
  thresholds but lets only a few indicators raise an alert. I wrote it after seeing the first results:
  see [docs/ALERT_RULES.md](docs/ALERT_RULES.md).
- **Three simulated incidents, two detected.** A change of format and a field with 31% of missing values are caught
  before the outcomes are known. A rise in motorcyclists from 11% to 19% of people is **not** detected (PSI 0.06).
- **SQL = Python.** 4 indicators recomputed in BigQuery over 22 months match the Python values.

## Method

1. **Freeze** the model on 2019-2022 (871,115 people in the full 2019-2025 data).
2. **Define normal** with 2023 only: every threshold is set before 2024 and 2025 are read.
3. **Score** each month in order and store the predictions. Outcomes arrive 60 days later. Running a month again adds no duplicate.
4. **Check** data quality, drift (PSI against the same month of 2023: watch at 0.10, strong at 0.25) and performance
   (orange beyond 2 standard deviations of 2023, red beyond 3 on the bad side).
5. **Alert** at most once per batch, with the causes, the suspect variables and one recommended action. Nothing is retrained automatically.

## Why it matters for baggage

Baggage tracking has the same shape: a prediction is recorded when a bag passes a checkpoint, its real journey is
known later, and a change in the data or a loss of reliability must be spotted quickly.

## Limits

- Production is simulated from historical data, published once a year.
- The 60-day delay is an assumption.
- 2024 and 2025 had already been used to evaluate the team's model.
- The limits come from only 12 months of 2023, so they are approximate.
- The model helps rank situations. It must not be used to judge a person.

## Commands

Windows PowerShell, Python 3.12, from the project folder:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt

python scripts/download_data.py      # ONISR files
python scripts/train_model.py        # frozen model
python scripts/build_reference.py    # thresholds from 2023
python scripts/run_all.py            # the 24 months
python scripts/replay_incidents.py   # the 3 simulated incidents
python scripts/load_bigquery.py --local-check   # SQL = Python, no Google account

python -m pytest                     # tests, no download needed
streamlit run app/streamlit_app.py   # the app only reads results/
```

## Credits

- **Data:** ONISR, [data.gouv.fr](https://www.data.gouv.fr), Licence Ouverte 2.0.
- **Data preparation and model settings:** ESILV team (Sharan Raj Janakiraman, Xinyu Zhu, Song Haoyu and Dan Fotsing).
  The reused code is in `src/upstream/`.
- **Monitoring:** Dan Fotsing.
