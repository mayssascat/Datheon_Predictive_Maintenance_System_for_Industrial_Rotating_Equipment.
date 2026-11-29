
# Predictive Maintenance for Industrial Rotating Equipment

An end-to-end machine-learning project that detects machine failures from sensor readings: **exploratory analysis → modelling → a deployable REST API with a monitoring dashboard**. Built during an internship project at Datheon on the public [AI4I 2020 Predictive Maintenance dataset](https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset).

> **Scope note.** The project goal is to predict failures 48 hours before breakdown. The AI4I 2020 data are independent snapshots with **no timestamps and no run-to-failure sequences**, so this repository delivers **current-failure detection**, not a 48-hour forecast. See [Limitations](#limitations) and [Roadmap](#roadmap).

## Results at a glance

| Task | What it delivers | Headline result |
|---|---|---|
| [1 - Data analysis](task1/) | Sensor inspection, class-imbalance handling, correlation matrices, failure-mode profiling | 339 failures in 10,000 rows (3.39%, about 28:1). HDF, PWF and OSF follow **exact threshold rules** that explain 287 of the 339 failures |
| [2 - Modelling](task2/) | Physics-based features, Random Forest / XGBoost with cross-validation, SMOTE tuning, PR curves, serialized model | Hold-out PR-AUC **0.895**; precision **0.947**, recall **0.794** at threshold 0.553 (68 test failures). Tuning and SMOTE gave no measurable gain |
| [3 - Service](task3/) | FastAPI service (`POST /predict`, Pydantic validation, Swagger) and Streamlit dashboard (live sensor simulation, health-score gauge, threshold alerts) | 25 automated tests; about 45 single-row requests/s per worker and about 20,000 readings/s in batch mode (1-vCPU sandbox) |

## Repository structure

```
.
├── data/
│   └── ai4i2020.csv                              # dataset (see Dataset & credits)
├── task1/                                        # exploratory analysis
│   ├── task1_predictive_maintenance_eda.ipynb    # full analysis notebook (outputs included)
│   ├── task1_eda_ai4i.py                         # script version, regenerates the figures
│   └── fig1_correlations.png · fig2_imbalance_modes.png · fig3_distributions.png
├── task2/                                        # modelling
│   ├── task2_feature_engineering_modeling.ipynb  # features, baselines, SMOTE tuning, evaluation, artifact export
│   ├── pm_features.py                            # feature engineering (must stay next to the artifact)
│   ├── predictive_maintenance_model.joblib       # serialized pipeline + threshold + metadata
│   ├── model_card.json · pr_curves.png
│   └── predict.py                                # score a CSV from the command line
├── task3/                                        # service + dashboard (has its own README)
│   ├── api/ · dashboard/ · model/ · tests/
│   └── benchmark.py · Dockerfile · docker-compose.yml · requirements.txt
└── requirements.txt                              # dependencies for tasks 1-2
```

## Getting started

```bash
git clone <your-repo-url> && cd predictive-maintenance
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The notebooks find the dataset in `data/`, so run them from inside their own task folder.

## Task 1 - Sensor inspection, imbalance, correlations, failure modes

```bash
cd task1 && jupyter notebook task1_predictive_maintenance_eda.ipynb      # or: python task1_eda_ai4i.py
```

- **Data:** 10,000 rows, no missing values or duplicates. The file is *not* a true time series (rpm and torque are uncorrelated from row to row, no timestamps).
- **Label consistency:** 9 failures have no failure-mode flag, 18 random-failure (RNF) rows are labelled "no failure", 24 rows have several simultaneous modes.
- **Correlations:** air vs process temperature 0.88, rpm vs torque -0.88. Linear correlation with failure is weak (torque 0.19), so failures are threshold-driven and tree models fit best.
- **Imbalance:** accuracy is meaningless (always predicting "no failure" scores 96.6%); evaluation uses PR-AUC, precision, recall and F1, with resampling only inside the training folds.
- **Failure modes** (validated against the labels):

| Mode | Count | Rule |
|---|---|---|
| HDF (heat dissipation) | 115 | temperature gap < 8.6 K **and** speed < 1380 rpm (exact) |
| PWF (power) | 95 | power < 3,500 W or > 9,000 W (exact) |
| OSF (overstrain) | 98 | tool wear x torque > 11,000 / 12,000 / 13,000 for type L / M / H (exact) |
| TWF (tool wear) | 46 | tool wear about 200-253 min, stochastic (no exact rule) |
| RNF (random) | 19 | noise |

![Correlation matrices](task1/fig1_correlations.png)

## Task 2 - Feature engineering and anomaly-detection modelling

```bash
cd task2 && jupyter notebook task2_feature_engineering_modeling.ipynb    # re-running takes a few minutes (hyper-parameter search)
```

- **Features:** `mech_power = torque x rpm`, `temp_diff` (process minus air temperature), `heat_dissipation_idx`, `wear_x_torque`, plus the raw inputs.
- **Pipeline:** feature engineering → scaler → SMOTE → classifier. SMOTE is distance-based, hence the scaler, and it runs only on training folds.
- **Protocol:** stratified 80/20 split; model selection and the alert threshold use training data only; the 2,000-row hold-out set (68 failures) is touched once.

| Model | CV PR-AUC | Hold-out PR-AUC |
|---|---|---|
| Random Forest, baseline | 0.897 | 0.889 |
| XGBoost, baseline | 0.852 | 0.893 |
| Random Forest + SMOTE, tuned | 0.903 | 0.895 |
| XGBoost + SMOTE, tuned | 0.888 | 0.895 |

All four models are statistically indistinguishable (bootstrap 95% CI of the final model: 0.823-0.950). The final model is the tuned Random Forest + SMOTE; at threshold 0.553 it reaches precision 0.947, recall 0.794 and F1 0.864 on the hold-out set. Raising recall to 0.90 would cost precision (about 0.42).

![Precision-Recall curves](task2/pr_curves.png)

**Score new data with the saved model:**

```bash
cd task2 && python predict.py new_readings.csv predictions.csv
# columns: Type, Air temperature [K], Process temperature [K], Rotational speed [rpm], Torque [Nm], Tool wear [min]
```

> The `.joblib` file is a pickle: only load artifacts you trust, with the library versions listed in `task2/model_card.json`.

## Task 3 - REST API and health-monitoring dashboard

```bash
cd task3 && pip install -r requirements.txt
uvicorn api.main:app --port 8000 --workers 2        # API; Swagger UI at http://localhost:8000/docs
streamlit run dashboard/streamlit_app.py            # dashboard at http://localhost:8501
```

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "product_type": "L", "air_temperature_k": 298.4, "process_temperature_k": 308.2,
  "rotational_speed_rpm": 1282, "torque_nm": 60.7, "tool_wear_min": 216 }'
```

- **API:** `POST /predict`, `POST /predict/batch` (1-1000 readings), `GET /health`, `GET /model/info`. Pydantic validation (enum, finite numbers, physical bounds, unknown fields rejected, HTTP 422 on errors); inputs outside the training range are flagged in `warnings`.
- **Health score** = 100 x (1 - failure probability). **Status** = worst of the model status (CRITICAL at probability >= 0.553, WARNING at >= half of it) and the rule alerts (HDF / PWF / OSF critical, 10% approach bands as warnings, TWF warning from 180 min of wear).
- **Dashboard:** sliders for all six sensors, one-click fault scenarios, *Manual* and *Live simulation* modes (noise and growing tool wear, self-refreshing charts), health-score gauge and alert list.
- **Tests:** `cd task3 && pip install -r requirements-dev.txt && pytest -q` (25 tests, including the dashboard via Streamlit's headless AppTest).
- **Docker:** `docker compose up --build` (Dockerfile and compose file are provided but have not been build-tested).

See [`task3/README.md`](task3/README.md) for design details and performance numbers.

## Limitations

- **No 48-hour horizon:** the data have no time axis, so the system detects *current* failure conditions only.
- **Synthetic, rule-generated data:** exact threshold rules mean the reported metrics overestimate real-world performance.
- **Small hold-out set:** 68 failures, so single-split metrics are noisy. TWF and RNF failures are essentially undetectable from sensor values.
- **Not production-hardened:** no authentication or rate limiting, no drift monitoring; the dashboard was tested headlessly, not in a browser.

## Roadmap

1. Obtain time-stamped run-to-failure logs and define the target "failure within the next 48 h".
2. Split by time and by machine; add rolling-window features; try survival / remaining-useful-life models.
3. Set the alert threshold from the real cost of a missed failure versus a false alarm, and calibrate probabilities.
4. Harden the service: authentication, monitoring, model registry, CI.

## Dataset & credits

Data: *AI4I 2020 Predictive Maintenance Dataset*, UCI Machine Learning Repository (S. Matzka, "Explainable Artificial Intelligence for Predictive Maintenance Applications", 2020). A copy of the CSV is included for convenience; check the UCI page for the license terms before redistributing it.

## License

MIT

*Built with ❤️ using scikit-learn, XGBoost, FastAPI, and Streamlit.*
