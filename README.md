# Diabetes Prediction API (FastAPI)

A REST API that serves the **best-performing model from Assignment 1** (Random Forest
Classifier) to predict whether a patient has diabetes from 15 clinical features.

## Project structure

```
diabetes-fastapi/
├── app/
│   ├── main.py            # FastAPI app, endpoints, error handlers
│   ├── schemas.py         # Pydantic schemas (input validation + responses)
│   └── model_service.py   # loads model + scaler, runs predictions
├── models/
│   ├── random_forest.joblib    # trained model (Assignment 1)
│   ├── min_max_scaler.joblib   # preprocessing: MinMaxScaler (Assignment 1)
│   └── model_info.json         # model metadata shown by GET /model
├── tests/
│   ├── test_api.py        # automated tests (pytest)
│   └── payloads/          # JSON files used by the curl examples
├── screenshots/           # evidence of curl requests
├── requirements.txt
└── README.md
```

## Model

| Item | Value |
|------|-------|
| Model | Random Forest Classifier (200 trees) |
| Preprocessing | Min-Max scaling (scaler fitted on the training set in Assignment 1) |
| Test accuracy / precision / recall | 1.00 / 1.00 / 1.00 (Assignment 1, synthetic data) |
| Output | `0` = Non-diabetic, `1` = Diabetic |

Incoming data is scaled with the same saved `MinMaxScaler` before the model predicts.

## Installation

Requires Python 3.12.

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (PowerShell)
pip install -r requirements.txt
```

## Run the API

```bash
uvicorn app.main:app --reload
```

- API: http://127.0.0.1:8000
- Interactive docs (Swagger): http://127.0.0.1:8000/docs

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Welcome message |
| GET | `/health` | API status and whether the model is loaded |
| GET | `/model` | Information about the deployed model |
| POST | `/predict` | Predict diabetes from patient data |

### Input fields for `POST /predict`

| Field | Type | Allowed values |
|-------|------|----------------|
| age | int | 1 - 120 |
| sex | int | 0 (female) or 1 (male) |
| bmi | float | 10 - 70 |
| systolic_bp | int | 60 - 250 |
| diastolic_bp | int | 30 - 150 |
| fasting_glucose | int | 40 - 500 |
| hba1c | float | 3 - 18 |
| fasting_insulin | float | 0 - 500 |
| total_cholesterol | int | 50 - 500 |
| hdl | int | 5 - 150 |
| ldl | int | 5 - 400 |
| triglycerides | int | 10 - 2000 |
| smoker | int | 0 or 1 |
| physically_active | int | 0 or 1 |
| family_history_diabetes | int | 0 or 1 |

All fields are required. Unknown extra fields are rejected.

### Success response

```json
{
  "model_name": "Random Forest Classifier",
  "prediction": 1,
  "predicted_class": "Diabetic",
  "probability_diabetic": 0.995
}
```

### Error responses

| Status | When |
|--------|------|
| 422 | Missing fields, wrong types, out-of-range values, unknown fields, malformed JSON |
| 503 | Model files could not be loaded |
| 500 | Unexpected server error |

```json
{
  "error": "Invalid input data",
  "details": [{"field": "age", "problem": "Input should be greater than or equal to 1", "type": "greater_than_equal"}]
}
```

## Testing with curl

Start the server in one terminal, then run these in a **second terminal** from the project folder.
On Windows PowerShell use `curl.exe` (plain `curl` is an alias for another command).

```bash
# 1. Welcome message
curl.exe http://127.0.0.1:8000/

# 2. Health check
curl.exe http://127.0.0.1:8000/health

# 3. Model information
curl.exe http://127.0.0.1:8000/model

# 4. Prediction (diabetic patient)
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@tests/payloads/valid_diabetic.json"

# 5. Prediction (non-diabetic patient)
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@tests/payloads/valid_non_diabetic.json"

# 6. Invalid values (negative age, sex=3, bmi="abc", glucose=9999) -> 422
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@tests/payloads/invalid_values.json"

# 7. Missing fields -> 422
curl.exe -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "@tests/payloads/missing_fields.json"
```

Add `-i` to any command to also see the HTTP status code, for example
`curl.exe -i -X POST ...`.

### Example outputs

```
GET /health        -> {"status":"ok","model_loaded":true}
POST /predict (4)  -> {"model_name":"Random Forest Classifier","prediction":1,"predicted_class":"Diabetic","probability_diabetic":0.995}
POST /predict (5)  -> {"model_name":"Random Forest Classifier","prediction":0,"predicted_class":"Non-diabetic","probability_diabetic":0.0}
Invalid values     -> 422 {"error":"Invalid input data","details":[...]}
Missing fields     -> 422 {"error":"Invalid input data","details":[... "Field required" ...]}
```

## Automated tests

```bash
pytest -q
```

9 tests cover all endpoints, invalid input, missing fields, unknown fields and malformed JSON.

## Notes

- The data is synthetic, so the near-perfect scores do not reflect real clinical performance.
- This API is for learning purposes and must not be used for real medical decisions.
