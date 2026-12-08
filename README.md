## Team Information

- **Group ID:** G260
- **Problem ID:** MP142
- **Project:** Cold Storage Spoilage (Patna)
- **Faculty:** Yadit Kumar
- **Batch:** 6

### Team Members

| Enrolment Number | Name |
|---|---|
| S24CSEU0614 | AadityaGoel |
| S24CSEU0562 | SreeyaAnne |
| S24CSEU0639 | KartikaySingh |
| S24CSEU2416 | Shreyasingh |
| S24CSEU0603 | NaiyarAzam |
# MP142 – Cold Storage Spoilage Prediction (Patna)



> An end-to-end Machine Learning and MLOps project to estimate agricultural produce spoilage in cold-storage conditions and demonstrate a workflow from data validation to model serving, monitoring, and candidate retraining.

## Project Overview

Cold storage helps preserve agricultural produce, but spoilage can still be affected by storage duration, temperature, humidity, power interruptions, handling, and storage conditions. This project builds a regression workflow to predict **`spoilage_pct`**, the estimated percentage of produce spoiled.

The project is organized into five stages:

1. **Stage 1 – Data Investigation & Quality Audit**
2. **Stage 2 – Data Cleaning & Preparation**
3. **Stage 3 – Model Development & Evaluation**
4. **Stage 4 – Experiment Tracking, API, Containerization & Deployment Configuration**
5. **Stage 5 – Monitoring, Logging & Candidate Retraining**

The repository demonstrates an ML lifecycle rather than only training a model in a notebook.

---

## Project Team

**Group ID:** G260  
**Group Name:** Cold Storage Spoilage  
**Project:** MP142 – Cold Storage Spoilage Prediction (Patna)

| S. No. | Team Member | University Enrolment Number |
|---:|---|---|
| 1 | Naiyar Azam | `S24CSEU0603` |
| 2 | Kartikay Singh | `S24CSEU0639` |
| 3 | Aaditya Goel | `S24CSEU0614` |
| 4 | Shreya Singh | `S24CSEU2416` |
| 5 | Sreeya Anne | `S24CSEU0562` |

---

## Problem Statement

Given storage and environmental information for an agricultural lot, predict its spoilage percentage. The prediction workflow uses eight input features:

| Feature | Description |
|---|---|
| `storage_days` | Number of days the produce has been stored |
| `temp_set_c` | Temperature setting in Celsius |
| `humidity_pct` | Humidity percentage |
| `power_cuts_hours` | Duration of power interruptions |
| `bag_weight_kg` | Bag weight in kilograms |
| `door_openings_per_day` | Number of daily chamber door openings |
| `crop` | Crop category |
| `chamber` | Storage chamber/category |

The prediction target is **`spoilage_pct`**.

---

## Project Highlights

- Dataset schema and data-quality auditing
- Duplicate, sensor, target-value and category-quality investigation
- Reproducible cleaning pipeline
- Numeric and categorical preprocessing
- Regression model comparison
- MLflow experiment tracking and model lifecycle workflow
- FastAPI prediction service
- Pydantic request validation
- Docker containerization
- API health checks and automated testing setup
- GitHub Actions workflow configuration
- Kubernetes deployment/service configuration
- Prediction logging
- Data drift monitoring
- Performance monitoring
- Monitoring summary API
- Candidate-model retraining without directly overwriting the champion model

---

## Dataset

The project includes three main data files:

| Dataset | Rows | Columns | Role |
|---|---:|---:|---|
| `train.csv` | 1,030 | 11 | Training data containing quality issues for investigation |
| `later.csv` | 300 | 11 | Later-period data for monitoring/retraining workflows |
| `holdout_features.csv` | 250 | 10 | Holdout features; target is not supplied |

The training data was investigated before model development. The project audit recorded issues such as:

- 30 exact duplicate records
- A stuck sensor interval affecting `door_openings_per_day`
- 14 target values with an approximately 10× scale error
- Inconsistent crop labels representing the same crop categories
- Checks for missing values, suspicious ranges, leakage, unit inconsistencies and sentinel values

> Dataset figures and findings refer to the project audit records. The holdout file contains features only and should not be used as labelled training data.

---

# Five-Stage Workflow

## Stage 1 – Data Investigation and Quality Audit

### Goal
Understand the provided data and identify quality problems before building models.

### What was done
- Inspected dataset dimensions, columns and data types.
- Checked the expected schema and required columns.
- Reviewed missing values and duplicate records.
- Examined numeric ranges and suspicious target values.
- Investigated categorical values and crop-label inconsistencies.
- Checked time-ordered readings for suspiciously constant sensor values.
- Considered leakage, sentinel values and potential unit inconsistencies.
- Recorded audit findings in structured reports/configuration.

### Issues identified
| Issue | Audit finding | Why it matters |
|---|---|---|
| Exact duplicates | 30 duplicated records | Duplicates can over-weight repeated observations |
| Stuck sensor readings | 86 readings in the identified interval | Constant sensor values may not represent actual operation |
| Target scale issue | 14 values were approximately 10× too high | Incorrect labels can distort model learning |
| Crop-label variations | Multiple raw labels mapped to three actual crop categories | Inconsistent labels fragment categorical features |

### Outcome
The data was not assumed to be clean simply because null values were absent. The audit established evidence-based cleaning rules for Stage 2.

---

### Stage 2 – Data Cleaning, Anomaly Investigation & Feature Engineering

The raw datasets undergo a structured cleaning and validation pipeline.

**Data cleaning operations:**
- Remove exact duplicate records.
- Investigate suspicious target values above 30 and apply the suspected ×10 correction rule where the corrected value falls within the valid range.
- Preserve original target values in a separate `spoilage_original` column for traceability.
- Normalize inconsistent crop labels into three canonical categories: `potato`, `onion`, and `apple`.
- Convert date columns into datetime format while preserving chronological information.

**Sensor anomaly investigation:**
- Detect potentially stuck sensors by identifying repeated sensor readings across consecutive dates.
- Record the chamber, sensor, constant value, affected rows, and date interval in a sensor investigation report.
- Flag suspicious readings for investigation without automatically modifying sensor values.

**Feature engineering and validation:**
- Retain the eight approved prediction input features.
- Do not create date-derived model features.
- Validate missing values, duplicate rows, crop categories, and target ranges.

**Outputs:**
- `data/processed/train_clean.csv`
- `data/processed/later_clean.csv`
- `data/processed/holdout_clean.csv`
- `reports/stage2/stage2_cleaning_report.json`
- `reports/stage2/target_anomaly_report.csv`
- `reports/stage2/sensor_investigation_report.csv`
---

## Stage 3 – Model Development and Evaluation

### Goal
Train multiple regression models using a consistent preprocessing and validation workflow, then compare their performance.

### Preprocessing

Numeric and categorical columns are processed separately.

| Feature type | Processing |
|---|---|
| Numeric | Median imputation and scaling |
| Categorical | Most-frequent imputation and one-hot encoding |

The project uses Scikit-learn components such as:

- `SimpleImputer`
- `StandardScaler`
- `OneHotEncoder`
- `ColumnTransformer`
- `Pipeline`

Keeping preprocessing and the estimator inside a pipeline helps ensure that the same transformations are applied during training and prediction.

### Train-validation split

- Training portion: 80%
- Validation portion: 20%
- `random_state = 42`

### Models evaluated

| Model | Validation MAE | Validation RMSE | Validation R² |
|---|---:|---:|---:|
| Linear Regression | **0.4196** | **0.5286** | **0.9421** |
| Gradient Boosting | 0.5328 | 0.6655 | 0.9082 |
| Random Forest | 0.6185 | 0.7623 | 0.8796 |

### Selected model

**Linear Regression** achieved the lowest recorded validation MAE among the evaluated models and was selected as the Stage 3 candidate based on the fixed validation split.

These values are validation results, not holdout or production-performance scores.

### Evaluation metrics

| Metric | Meaning | Better direction |
|---|---|---|
| MAE | Average absolute prediction error | Lower |
| RMSE | Penalizes larger errors more strongly | Lower |
| R² | Measures model fit relative to a mean baseline | Higher |
| MAPE | Error expressed as a percentage of actual values | Lower |

---

## Stage 4 – MLflow, API, Docker and Deployment Configuration

### Goal
Turn the trained model into an application that can be accessed over HTTP and packaged into a consistent runtime environment.

### MLflow experiment tracking

MLflow is used to record experiment information, parameters, metrics and artifacts.

| Item | Configuration / role |
|---|---|
| Experiment | `MP142_Spoilage_Prediction` |
| Registered model | `MP142_Spoilage_Model` |
| Tracking backend | SQLite (`mlflow.db`) |
| Metrics | Validation MAE, RMSE and R² |
| Data fingerprint | SHA-256 hash of source data |
| Model lifecycle | Candidate/selected model and champion alias workflow |

### FastAPI application

The API is implemented in `app/main.py`.

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Root/API information |
| `/health` | GET | Health check and model-loaded status |
| `/predict` | POST | Predict spoilage from input features |
| `/monitoring/drift` | POST | Check data drift using logged data |
| `/monitoring/performance` | POST | Calculate and log prediction performance |
| `/monitoring/mlflow` | POST | Track monitoring metrics with MLflow |
| `/monitoring/dashboard` | GET | Return monitoring summary data |
| `/monitoring/retrain` | POST | Train a separate candidate model |

### Request validation

Pydantic schemas validate incoming requests before model inference.

Project-specific validation includes:
- Rejecting `power_cuts_hours` greater than 150
- Rejecting `temp_set_c` below 0
- Checking that the expected feature fields and types are supplied

Invalid input is rejected by the API instead of being passed to the model.

### Docker

Docker packages the application and its Python dependencies into a container image.

Key files:

- `Dockerfile`
- `requirements.txt`
- `.dockerignore`

Example workflow:

```bash
docker build -t mp142-api:1.0 .
docker run -p 8000:8000 mp142-api:1.0
```

The API is exposed on port `8000` in the container workflow.

### Automated testing and CI

- Pytest is used for automated tests.
- FastAPI `TestClient` can be used to test routes without manually interacting with a browser.
- GitHub Actions workflow configuration is included under `.github/workflows/`.

### Kubernetes configuration

Kubernetes manifests are included in the `k8s/` directory for deployment configuration, including Deployment and Service resources and health-probe configuration.

> Configuration files are included in the repository. A live Kubernetes cluster deployment is not claimed unless separately verified.

---

## Stage 5 – Monitoring, Logging and Candidate Retraining

### Goal
Observe model behavior after prediction and provide a workflow for evaluating a newly trained model.

### 5.1 Prediction logging

Prediction inputs and outputs are recorded so that model activity can be reviewed later.

### 5.2 Data drift detection

The monitoring code compares baseline and recent feature distributions to identify potential changes in incoming data.

Drift monitoring is useful because a model trained on older conditions may receive data with a different distribution over time.

### 5.3 Performance monitoring

When actual values become available, the system calculates:

- MAE
- RMSE
- R²
- MAPE

Performance results are logged so they can be compared across evaluation periods.

### 5.4 MLflow monitoring

Monitoring metrics can be recorded in MLflow to preserve the monitoring run and associated results.

### 5.5 Monitoring summary API

`GET /monitoring/dashboard` returns backend monitoring summary information, such as:

- Total logged predictions
- Prediction summary statistics
- Recent prediction records
- Latest available performance information

This endpoint provides dashboard data. It is not itself a graphical frontend dashboard.

### 5.6 Candidate retraining

The retraining endpoint accepts a dataset path and target column, validates the target and trains a candidate model.

The candidate model is saved separately:

```text
models/
├── model.joblib
└── candidate_model.joblib
```

### Champion vs Candidate

| Model | Purpose |
|---|---|
| Champion | Current selected model used by the serving workflow |
| Candidate | Newly trained model that must be evaluated before promotion |

A candidate should not automatically replace the champion. It should first be compared using a consistent evaluation dataset and agreed performance criteria.

---

# Project Architecture

```text
                ┌──────────────────────┐
                │     Raw Datasets    │
                │ train / later /     │
                │ holdout features    │
                └──────────┬───────────┘
                           |
                           v
                ┌──────────────────────┐
                │ Stage 1: Data Audit  │
                │ Quality checks       │
                │ findings & reports   │
                └──────────┬───────────┘
                           |
                           v
                ┌──────────────────────┐
                │ Stage 2: Cleaning    │
                │ Duplicate handling   │
                │ Sensor/target fixes │
                │ Category normalize  │
                └──────────┬───────────┘
                           |
                           v
                ┌──────────────────────┐
                │ Stage 3: ML Pipeline │
                │ Preprocessing        │
                │ Model comparison    │
                │ Validation metrics │
                └──────────┬───────────┘
                           |
                           v
                ┌──────────────────────┐
                │ Stage 4: MLflow     │
                │ FastAPI             │
                │ Docker              │
                │ Deployment configs  │
                └──────────┬───────────┘
                           |
                           v
                ┌──────────────────────┐
                │ Stage 5: Monitoring │
                │ Prediction logs     │
                │ Drift & performance │
                │ Candidate retraining│
                └──────────────────────┘
```

---

## Repository Structure

```text
MP142-Cold-Storage-Spoilage-Patna/
│
├── .dvc/                       # DVC metadata/configuration
├── .github/                    # GitHub workflows
├── app/
│   └── main.py                 # FastAPI application
├── data/
│   ├── raw/                    # Original datasets
│   └── processed/                # Cleaned/processed datasets
├── k8s/                         # Kubernetes configuration
├── mlruns/                       # MLflow run/artifact storage
├── models/                        # Saved model artifacts
├── notebooks/                      # Exploratory notebooks
├── predictions/                    # Prediction outputs
├── report/                         # Stage reports
├── reports/                         # Metrics/findings outputs
├── src/
│   └── mp142/                     # Reusable source code
│       └── stage5/
│           └── monitoring.py        # Monitoring/retraining functions
├── tests/                           # Automated tests
├── Dockerfile                      # Container build instructions
├── .dockerignore                   # Docker build exclusions
├── .dvcignore                     # DVC exclusions
├── findings.yaml                    # Recorded findings
├── params.yaml                      # Project parameters
├── requirements.txt                  # Dependencies
├── mlflow.db                       # MLflow tracking database
├── PROBLEM.md                       # Problem specification
├── GROUP.md                          # Group information
└── STUDENT_HANDBOOK.md               # Project handbook
```

> The exact file tree may evolve as the project changes. This README describes the main structure and purpose of key components.

---

## Tech Stack

| Category | Technology |
|---|---|
| Language | Python |
| Data handling | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Regression | Linear Regression, Random Forest, Gradient Boosting |
| Preprocessing | SimpleImputer, StandardScaler, OneHotEncoder |
| Pipeline | Pipeline, ColumnTransformer |
| Experiment Tracking | MLflow |
| Tracking Database | SQLite |
| API | FastAPI |
| Request Validation | Pydantic |
| ASGI Server | Uvicorn |
| Testing | Pytest, FastAPI TestClient |
| Containerization | Docker |
| CI | GitHub Actions |
| Deployment configuration | Kubernetes YAML |
| Version Control | Git, GitHub |
| Data Versioning | DVC |
| Configuration | YAML, JSON |

---

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/Naiyar603/MP142-Cold-Storage-Spoilage.git
cd MP142-Cold-Storage-Spoilage
```

### 2. Create a virtual environment

**Windows PowerShell**

```powershell
python -m venv MP142.env
.\MP142.env\Scripts\Activate.ps1
```

**Linux/macOS**

```bash
python -m venv MP142.env
source MP142.env/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the API

```bash
uvicorn app.main:app --reload
```

### 5. Open API documentation

Visit:

- API root: http://127.0.0.1:8000/
- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

---

## Example Prediction Request

Example request body for `POST /predict`:

```json
{
  "storage_days": 20,
  "temp_set_c": 4.0,
  "humidity_pct": 85.0,
  "power_cuts_hours": 2.0,
  "bag_weight_kg": 25.0,
  "door_openings_per_day": 5,
  "crop": "potato",
  "chamber": "A"
}
```

The API returns a prediction response containing the estimated spoilage value. The exact response schema should be checked in the current API implementation.

---

## Run Tests

```bash
pytest
```

---

## Run with Docker

```bash
docker build -t mp142-api:1.0 .
docker run --rm -p 8000:8000 mp142-api:1.0
```

Then open:

http://127.0.0.1:8000/docs

---

## Monitoring Endpoints

| Endpoint | Description |
|---|---|
| `POST /monitoring/drift` | Detect potential changes in logged input data |
| `POST /monitoring/performance` | Calculate/log model performance when actual values are available |
| `POST /monitoring/mlflow` | Log monitoring data to MLflow |
| `GET /monitoring/dashboard` | Return monitoring summary |
| `POST /monitoring/retrain` | Train a separate candidate model |

Monitoring endpoints require the request fields defined in the API schemas. Refer to `app/main.py` for the exact request format.

---

## Limitations

- Validation metrics are based on the recorded Stage 3 validation split.
- Validation scores should not be treated as final holdout or real-world production scores.
- Data drift is a signal for investigation, not proof that model performance has degraded.
- A candidate model should be evaluated before promotion.
- The monitoring summary endpoint provides data; a separate frontend is needed for a visual dashboard.
- Kubernetes configuration is present, but configuration is not the same as a verified live deployment.

---

## Future Scope

- Evaluate the final model on a labelled holdout or future-period dataset.
- Add a graphical monitoring dashboard.
- Add alerting for meaningful drift and performance degradation.
- Establish a scheduled candidate-retraining workflow.
- Add a formal champion-versus-candidate promotion gate.
- Deploy and validate the Kubernetes configuration in a real cluster.
- Improve explainability with feature importance or model interpretation methods.

---

## Project Credits

This project was developed collaboratively by the five members of **Group G260 – Cold Storage Spoilage** listed in the Project Team section above.

**Programme:** B.Tech CSE
**Project:** MP142 – Cold Storage Spoilage Prediction (Patna)

GitHub Repository: [MP142-Cold-Storage-Spoilage](https://github.com/Naiyar603/MP142-Cold-Storage-Spoilage)

---

## Acknowledgement

This project was developed as an academic MLOps project to explore the complete lifecycle of a machine-learning application—from data quality investigation and model training to API serving, containerization, monitoring and retraining.
