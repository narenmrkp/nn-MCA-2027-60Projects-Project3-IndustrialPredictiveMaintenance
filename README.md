<div align="center">

# 🏭 PredictMaint AI
### Industrial Machinery Predictive Maintenance & Failure Intelligence
**Project 03 / 60 · Data Science & Machine Learning Portfolio**

![Python](https://img.shields.io/badge/Python-ML-3776AB?logo=python)
![CatBoost](https://img.shields.io/badge/CatBoost-Selected-FFCC00)
![FastAPI](https://img.shields.io/badge/FastAPI-REST-009688?logo=fastapi)
![Gradio](https://img.shields.io/badge/Gradio-Dashboard-F97316)
![Tests](https://img.shields.io/badge/API_tests-24%2F24_passed-16A34A)
![Data](https://img.shields.io/badge/Data-Synthetic-8B5CF6)

**Developed by Narendra Nandyala**  
**Former Jr Works Manager (Group-B Gazetted, Ministry of Defence, Govt of India)**

[GitHub Profile](https://github.com/narenmrkp)

</div>

---

## 01 · Executive summary
PredictMaint AI is a corporate-style decision-support prototype for manufacturing maintenance teams. It estimates machine failure probability over the next 24 hours, identifies likely failure modes conditional on failure, ranks fleet exposure and simulates maintenance budget allocation. It combines a Gradio analytical application with an authenticated FastAPI service, using the same saved models without retraining.

| Portfolio KPI | Recorded result |
|---|---:|
| Synthetic machine-day observations | 60,000 |
| Simulated physical assets | 500 |
| Temporal holdout observations | 9,000 |
| Input features / failure modes | 16 / 6 |
| Selected binary model | CatBoost |
| Holdout ROC-AUC / PR-AUC | 0.6897 / 0.2883 |
| Review threshold recall | 99.59% |
| Conditional diagnosis accuracy | 66.91% |
| Automated API checks | 24/24 |
| Saved reference checks | 2/2 |
| Simulated maintenance ROI | 232.39% |

> Research and portfolio prototype using synthetic data. Not a certified machinery safety system or evidence of realized savings.

## 02 · Business problem and solution
Reactive maintenance can cause downtime, repair costs and production disruption. Calendar-based maintenance may consume resources on assets that do not require immediate attention. This prototype supports risk-based engineering review, failure-mode investigation, cost-sensitive prioritization and transparent scenario analysis. Intended stakeholders include maintenance engineers, reliability teams, plant managers and ML engineers.

## 03 · Architecture
```mermaid
flowchart TD
 A[Synthetic machine-day sensor data] --> B[Chronological data splits]
 B --> C[Train CatBoost, XGBoost, LightGBM]
 B --> D[Train conditional diagnosis model]
 C --> E[Separate probability calibration]
 E --> F[Validation selection and cost threshold]
 F --> G[Temporal holdout evaluation]
 G --> H[Saved model bundle and reports]
 D --> H
 H --> I[Shared inference logic]
 I --> J[Gradio dashboard]
 I --> K[FastAPI and API key validation]
 K --> L[Swagger and automated tests]
 J --> M[Risk, SHAP, fleet and maintenance insights]
 K --> M
 L --> N[ZIP evidence reports]
```
```mermaid
flowchart LR
 A[Machine profile] --> B[Schema and feature order]
 B --> C[Native CatBoost dataframe]
 C --> D[Raw failure probability]
 D --> E[Clipped log odds]
 E --> F[Logistic calibration]
 F --> G[24-hour calibrated risk]
 B --> H[Multiclass diagnosis]
 H --> I[Conditional mode probabilities]
 G --> J[Risk band and expected exposure]
 I --> J
 J --> K[Engineering review and budget prioritization]
```

## 04 · Dataset and temporal validation
Five machine types: CNC, Compressor, Hydraulic Press, Motor and Pump. Synthetic observations span January–April 2026. The four recorded splits contain 58,500 observations; 1,500 observations are outside these splits, consistent with the three one-day gaps. Confirm exclusion logic in the training notebook before claiming formal leakage prevention.

| Split | Records | Start | End | Failure Rate (%) |
| --- | --- | --- | --- | --- |
| Training | 35500 | 2026-01-01 00:00:00 | 2026-03-12 00:00:00 | 14.0400 |
| Calibration | 5500 | 2026-03-14 00:00:00 | 2026-03-24 00:00:00 | 13.7100 |
| Validation | 8500 | 2026-03-26 00:00:00 | 2026-04-11 00:00:00 | 13.9300 |
| Test | 9000 | 2026-04-13 00:00:00 | 2026-04-30 00:00:00 | 13.4300 |

### Feature contract
| Group | Features |
|---|---|
| Asset | machine_type, machine_age, operating_hours |
| Mechanical | vibration, rpm, torque, pressure, tool_wear, load_percent |
| Electrical | motor_current |
| Thermal | temperature, ambient_temperature, cooling_efficiency |
| Maintenance and condition | days_since_maintenance, oil_quality, noise_level |

`machine_type` is categorical; the remaining 15 features are numeric. Preserve training feature order and native categorical representation.

## 05 · Model training and evaluation
Model selection uses validation PR-AUC, with separate calibration and temporal test sets. CatBoost achieved the strongest reported validation PR-AUC and test discrimination among the three candidates.

### Validation metrics
| Model | Validation PR-AUC | Validation ROC-AUC | Validation Brier | Training Seconds |
| --- | --- | --- | --- | --- |
| CatBoost | 0.2938 | 0.6992 | 0.1112 | 10.1000 |
| XGBoost | 0.2796 | 0.6907 | 0.1123 | 1.3500 |
| LightGBM | 0.2741 | 0.6896 | 0.1126 | 1.1900 |

### Independent temporal test metrics
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC | Brier Score |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 0.8678 | 0.5826 | 0.0554 | 0.1012 | 0.6897 | 0.2883 | 0.1083 |
| LightGBM | 0.8661 | 0.5244 | 0.0356 | 0.0666 | 0.6776 | 0.2745 | 0.1093 |
| XGBoost | 0.8656 | 0.4945 | 0.0372 | 0.0692 | 0.6783 | 0.2681 | 0.1096 |

The no-failure baseline accuracy is 86.57%. The selected model's 86.78% accuracy therefore must not be interpreted as strong failure detection; default recall is only 5.54%. PR-AUC exceeds the holdout failure prevalence of 13.43%, but discrimination remains moderate.

## 06 · Calibration and cost-sensitive review
The saved logistic calibrator receives clipped log-odds of the native CatBoost probability, not the probability directly. Risk bands: LOW below 0.04; MEDIUM from 0.04 to below 0.60; HIGH from 0.60 to below 0.85; CRITICAL at or above 0.85.

| Model | Threshold | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP | Estimated Cost |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CatBoost | 0.0400 | 0.1486 | 0.1359 | 0.9959 | 0.2391 | 133 | 7658 | 5 | 1204 | 39040000 |

| Actual / predicted | No review | Review |
|---|---:|---:|
| No failure | 133 | 7,658 |
| Failure | 5 | 1,204 |

The review policy detects 1,204 of 1,209 failure events, but flags 8,862 of 9,000 observations. Precision is only 13.59%; this is a broad screening policy, not an automatic maintenance order. Reported estimated cost is ₹39,040,000 under the assumed loss and inspection cost model (5 × ₹150,000 + 7,658 × ₹5,000). Operational capacity and actual intervention costs require separate validation.

## 07 · Conditional failure diagnosis
| Unnamed: 0 | precision | recall | f1-score | support |
| --- | --- | --- | --- | --- |
| Bearing Failure | 0.7405 | 0.8078 | 0.7727 | 385.0000 |
| Electrical Failure | 0.4225 | 0.2439 | 0.3093 | 123.0000 |
| Mechanical Overload | 0.6730 | 0.7282 | 0.6995 | 195.0000 |
| Pressure System Failure | 0.6367 | 0.6502 | 0.6434 | 283.0000 |
| Thermal Failure | 0.5079 | 0.3200 | 0.3926 | 100.0000 |
| Tool Wear Failure | 0.7097 | 0.8943 | 0.7914 | 123.0000 |

Accuracy: 66.91%; macro F1: 0.6015; weighted F1: 0.6539; support: 1,209 failure events. Electrical and thermal diagnosis recall is particularly weak. A mode probability is conditional on failure; joint probability = calibrated failure probability × conditional mode probability. Neither is a confirmed diagnosis.

## 08 · Explainable AI
Global mean absolute SHAP importance ranks the model features as follows. SHAP describes model attribution, not causation.

| Feature | Mean Absolute SHAP |
| --- | --- |
| days_since_maintenance | 0.2174 |
| vibration | 0.1369 |
| operating_hours | 0.0966 |
| oil_quality | 0.0928 |
| tool_wear | 0.0897 |
| machine_age | 0.0770 |
| torque | 0.0654 |
| pressure | 0.0644 |
| noise_level | 0.0617 |
| load_percent | 0.0594 |
| motor_current | 0.0426 |
| temperature | 0.0338 |
| ambient_temperature | 0.0261 |
| cooling_efficiency | 0.0212 |
| machine_type | 0.0181 |
| rpm | 0.0126 |

## 09 · Industrial business intelligence
Latest simulated fleet snapshot (2026-04-30): 500 assets; 8 LOW, 491 MEDIUM, 1 HIGH, 0 CRITICAL. Expected 24-hour failure exposure: ₹10,333,302.32 (sum of probability × assumed ₹150,000 loss per failure).

| Maintenance optimization scenario | Result |
|---|---:|
| Budget / expenditure | ₹500,000 |
| Cost per maintenance | ₹10,000 |
| Assumed effectiveness | 60% |
| Selected assets | 50 |
| Expected failures prevented | 11.08 |
| Expected downtime avoided | 88.64 hours |
| Expected loss avoided | ₹1,661,959.60 |
| Expected net benefit | ₹1,161,959.60 |
| Simulated ROI | 232.39% |

For each asset, expected avoided loss = failure probability × assumed effectiveness × loss per failure. Expected net value subtracts maintenance cost. Rank positive net values and select within budget. This equal-cost scenario is not a general constrained scheduling optimizer. ROI = net benefit / expenditure × 100. Downtime assumes eight hours per prevented failure.

Saved what-if example: 60.6072% → 39.3888% (21.22 percentage points), exposure ₹90,910.73 → ₹59,083.19. The ₹31,827.54 reduction is predictive sensitivity, not causal evidence or a safe operating instruction.

## 10 · REST API and Swagger
FastAPI, Pydantic validation, API key header `X-API-Key`, Uvicorn and OpenAPI. The following routes were exercised in the Colab runtime.

| Method | Route | Purpose |
|---|---|---|
| GET | `/health` | Health and model status |
| GET | `/model/info` | Model metadata and thresholds |
| POST | `/predict` | Single machine inference |
| POST | `/predict/batch` | Batch inference |
| POST | `/diagnose` | Conditional mode diagnosis |
| POST | `/what-if` | Scenario sensitivity |
| POST | `/maintenance/optimize` | Budget prioritization |
| GET | `/fleet` | Fleet report and risk filters |
| GET | `/analytics` | Executive statistics |
| GET | `/metrics` | Model evaluation |
| GET | `/docs` | Swagger UI |
| GET | `/openapi.json` | OpenAPI schema |

### Sample request (saved high-risk reference)
```json
{
  "machine_type": "CNC",
  "machine_age": 16.42,
  "operating_hours": 29894.0,
  "temperature": 62.48,
  "vibration": 6.43,
  "rpm": 2176.0,
  "torque": 15.52,
  "pressure": 4.46,
  "motor_current": 21.25,
  "oil_quality": 34.23,
  "tool_wear": 220.76,
  "load_percent": 31.01,
  "ambient_temperature": 24.43,
  "days_since_maintenance": 363,
  "noise_level": 60.63,
  "cooling_efficiency": 83.39
}
```
Expected probability: 0.6060715466; HIGH; Tool Wear Failure. The complete saved request collection is `Swagger_Test_Samples.json` inside the API reports ZIP.

### Maintenance request
```json
{
  "budget": 500000,
  "cost_per_maintenance": 10000,
  "loss_per_failure": 150000,
  "effectiveness_percent": 60,
  "downtime_per_failure": 8
}
```

## 11 · Quality assurance — 24/24 passed
Mean response: 12.05 ms; P95: 20.34 ms. Sequential local Colab smoke tests, not production throughput or SLA measurements.

| Test | Method | Endpoint | Expected | Actual | Response_ms | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Health Check | GET | /health | 200 | 200 | 3.78 | PASS |
| Model Information | GET | /model/info | 200 | 200 | 4.66 | PASS |
| High Risk Prediction | POST | /predict | 200 | 200 | 12.3 | PASS |
| Low Risk Prediction | POST | /predict | 200 | 200 | 13.2 | PASS |
| Batch Prediction | POST | /predict/batch | 200 | 200 | 19.05 | PASS |
| Failure Mode Diagnosis | POST | /diagnose | 200 | 200 | 12.65 | PASS |
| What-if Analysis | POST | /what-if | 200 | 200 | 19.62 | PASS |
| Maintenance Optimization | POST | /maintenance/optimize | 200 | 200 | 14.42 | PASS |
| Fleet Risk Report | GET | /fleet | 200 | 200 | 10.76 | PASS |
| Fleet High Risk Filter | GET | /fleet?risk_level=HIGH | 200 | 200 | 8.15 | PASS |
| Executive Analytics | GET | /analytics | 200 | 200 | 20.47 | PASS |
| Model Performance | GET | /metrics | 200 | 200 | 6.63 | PASS |
| Swagger Documentation | GET | /docs | 200 | 200 | 3.07 | PASS |
| OpenAPI Schema | GET | /openapi.json | 200 | 200 | 87.1 | PASS |
| Missing API Key | POST | /predict | 401 | 401 | 7.23 | PASS |
| Invalid API Key | GET | /metrics | 401 | 401 | 3.22 | PASS |
| Invalid Sensor Value | POST | /predict | 422 | 422 | 3.83 | PASS |
| Invalid Machine Type | POST | /predict | 422 | 422 | 3.73 | PASS |
| Empty Batch Validation | POST | /predict/batch | 422 | 422 | 3.59 | PASS |
| Invalid Maintenance Budget | POST | /maintenance/optimize | 422 | 422 | 4.29 | PASS |
| Invalid Effectiveness | POST | /maintenance/optimize | 422 | 422 | 3.46 | PASS |
| Incorrect JSON Schema | POST | /predict | 422 | 422 | 4.02 | PASS |
| Zero Maintenance Budget | POST | /maintenance/optimize | 200 | 200 | 12.09 | PASS |
| Invalid Fleet Limit | GET | /fleet?limit=1000 | 422 | 422 | 7.95 | PASS |

### Training-serving consistency
| Reference | Expected probability | Actual probability | Absolute error | Risk | Mode |
|---|---:|---:|---:|---|---|
| High | 0.6060715466025556 | 0.6060715466 | 2.56e-12 | HIGH | Tool Wear Failure |
| Low | 0.031651496637535005 | 0.0316514966 | 3.75e-11 | LOW | Pressure System Failure |

Both diagnosis errors are zero; reported fleet risk label agreement is 100%. No model retraining was required. The API summary reports zero binary reference error at its comparison precision; the detailed CSV preserves tiny floating-point differences. Passing tests establish the tested behavior, not perfect ML accuracy or comprehensive security.

## 12 · Suggested repository layout
```text
PredictMaint-AI/
├── README.md
├── notebooks/
│   ├── 01_training_and_gradio.ipynb
│   └── 02_fastapi_backend.ipynb
├── artifacts/
│   └── PredictMaint_Project_03.zip
├── reports/
│   └── PredictMaint_API_Reports.zip
├── screenshots/
│   ├── Project-3.1.png ... Project-3.9.png
│   ├── swagger.png
│   └── api-tests.png
├── requirements.txt
└── .gitignore
```
This is a proposed layout, not a claim that these notebook filenames or dependency manifest already exist. Save the actual Colab notebooks under these names or update the paths.

### Artifact inventory

**Training and application archive**

- `EDA_Dashboard.png`
- `Failure_Diagnosis_Report.csv`
- `Fleet_Risk.png`
- `Fleet_Segmentation.csv`
- `Global_SHAP.png`
- `Global_SHAP_Importance.csv`
- `Industrial_Sensor_Dataset.csv`
- `Inference_Reference_Samples.json`
- `Latest_Fleet_Risk_Report.csv`
- `Machine_Day_Risk_Report.csv`
- `Model_Performance.csv`
- `Optimized_Test_Metrics.csv`
- `PredictMaint_Model.joblib`
- `Prediction_History.csv`
- `ROC_PR_Curves.png`
- `Temporal_Split_Summary.csv`
- `Threshold_Cost.png`
- `Threshold_Optimization.csv`
- `Validation_Metrics.csv`

**API evidence archive**

- `API_Prediction_Results.csv`
- `API_Test_Summary.json`
- `Batch_Prediction.json`
- `Executive_Analytics.json`
- `Failure_Diagnosis.json`
- `Fleet_Risk_Report.json`
- `Health_Check.json`
- `Maintenance_Optimization.json`
- `Model_Consistency_Report.csv`
- `Model_Information.json`
- `Model_Metrics.json`
- `OpenAPI_Schema.json`
- `PredictMaint_API_Test_Report.csv`
- `Swagger_Test_Samples.json`
- `What_If_Analysis.json`

## 13 · Reproduce in Google Colab
1. Open the original Phase 1–2 notebook; install its recorded dependencies and run it to reproduce training and Gradio, or reuse the trusted saved model bundle.
2. Upload `PredictMaint_Project_03.zip` to the Colab runtime. Run the Phase 3 backend cell to load the artifacts, verify references, start the API and run tests without retraining.
3. Open the generated Swagger URL (local port 8003 in the recorded run). Authorize using the private runtime key. Do not commit the key, notebook secret outputs or temporary proxy URLs.
4. Run the saved JSON examples. Download the report ZIP using:
```python
from google.colab import files
files.download('/content/PredictMaint_API_Reports.zip')
```
Core stack: Python, pandas, NumPy, scikit-learn, CatBoost, XGBoost, LightGBM, SHAP, Gradio, FastAPI, Pydantic, Uvicorn, joblib and requests. Export the actual working dependency versions from Colab before publishing a pinned requirements file. Only deserialize trusted joblib artifacts.

## 14 · Application screenshots
Upload the nine existing screenshots into `screenshots/`. Uncomment the placeholders below once the corresponding files are committed. Add Swagger and QA screenshots with secrets redacted.

### Application screenshot 1
<!-- ![PredictMaint application view 1](screenshots/Project-3.1.png) -->

### Application screenshot 2
<!-- ![PredictMaint application view 2](screenshots/Project-3.2.png) -->

### Application screenshot 3
<!-- ![PredictMaint application view 3](screenshots/Project-3.3.png) -->

### Application screenshot 4
<!-- ![PredictMaint application view 4](screenshots/Project-3.4.png) -->

### Application screenshot 5
<!-- ![PredictMaint application view 5](screenshots/Project-3.5.png) -->

### Application screenshot 6
<!-- ![PredictMaint application view 6](screenshots/Project-3.6.png) -->

### Application screenshot 7
<!-- ![PredictMaint application view 7](screenshots/Project-3.7.png) -->

### Application screenshot 8
<!-- ![PredictMaint application view 8](screenshots/Project-3.8.png) -->

### Application screenshot 9
<!-- ![PredictMaint application view 9](screenshots/Project-3.9.png) -->

### Swagger and automated QA
<!-- ![Swagger UI](screenshots/swagger.png) -->
<!-- ![24 API tests](screenshots/api-tests.png) -->

## 15 · Troubleshooting
| Symptom | Resolution |
|---|---|
| CatBoost categorical input error | Pass ordered native DataFrame with machine_type as categorical input, not a numeric transformed array. |
| Probability mismatch | Restore saved calibrator and exact clipped log-odds transform; compare saved references before serving. |
| HTTP 401 | Use correct private X-API-Key; never paste secrets into GitHub. |
| HTTP 422 | Check OpenAPI field types, ranges, enum values and request wrappers. |
| Port already in use | Stop prior server or use an available port and update the URL. |
| Colab proxy expired | Restart the backend and open a fresh runtime-generated Swagger URL. |
| Gradio download fails | Use Colab files.download directly. |
| Model load fails | Check archive integrity, trusted provenance and compatible library versions. |

## 16 · Limitations and production roadmap
- Synthetic data; no real factory sensor validation, unseen-machine generalization or demonstrated deployment.
- High false-positive burden at the 4% review threshold; assess inspection capacity and alternative policies.
- Moderate binary discrimination and imperfect conditional diagnosis, especially electrical and thermal failures.
- Temporal splitting reduces some leakage risks but does not establish complete leakage prevention or unseen-asset validation.
- SHAP and what-if outputs are non-causal; simulated ROI depends on unvalidated effectiveness and cost assumptions.
- API key and sequential tests are prototype controls; production needs TLS, managed secrets, authorization, rate limits, monitoring and concurrent load testing.
- Future work: industrial IoT ingestion, CMMS integration, drift monitoring, external validation and engineer-approved maintenance workflows. These are not implemented claims.
- No safety certification. Follow manufacturer guidance and approved engineering and safety procedures.

## 17 · Author
**Narendra Nandyala**  
**Former Jr Works Manager (Group-B Gazetted, Ministry of Defence, Govt of India)**

Portfolio focus: applied machine learning, industrial analytics, explainable AI, model serving and business decision support. This independent portfolio project is not an official Ministry of Defence system or endorsement.

**Project status:** prototype implementation and recorded API tests completed; repository publication and production validation are separate milestones.
