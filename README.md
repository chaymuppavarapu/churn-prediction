# Churn Prediction + RAG (FastAPI)

Production-style MVP for churn prediction with retrieval-augmented explanations.

## Folder Structure

```
churn/
├── app/
│   ├── __init__.py
│   ├── api.py
│   ├── data.py
│   ├── model.py
│   └── rag.py
├── data/
│   └── sample_users.csv
├── streamlit_app.py
├── artifacts/                # Auto-created model artifacts
├── requirements.txt
└── README.md
```

## Setup

1. Create and activate a virtual environment:
   - Windows PowerShell:
     - `python -m venv .venv`
     - `.venv\Scripts\Activate.ps1`
2. Install dependencies:
   - `pip install -r requirements.txt`
3. (Optional) Enable OpenAI-generated explanations:
   - `setx OPENAI_API_KEY "your_api_key_here"`
   - Restart shell after setting env variable.
4. (Optional) Use real training data:
   - Ensure your CSV has columns:
     - `user_id`, `session_count`, `last_active_days`, `avg_session_time`, `purchase_frequency`, `support_tickets`, `churn_label`
   - Set environment variable:
     - `setx CHURN_DATA_PATH "C:\path\to\your\real_churn_data.csv"`
   - Restart shell after setting env variable.

## Run API

```bash
uvicorn app.api:app --reload
```

The API will train and persist a model on first startup.

## Run Dashboard (Bonus)

```bash
streamlit run streamlit_app.py
```

The dashboard includes:
- churn distribution
- global feature importance
- user-level churn explanation with RAG context

## Endpoints

- `POST /predict` -> churn probability + risk level + top factors
- `POST /explain` -> churn probability + RAG explanation + top factors
- `GET /insights` -> global model feature importance
- `GET /health` -> service status + model metrics
- `POST /retrain` -> force retrain model (optional `data_path`)

`/explain` uses SHAP-style local contributions when available and falls back to a deterministic proxy if SHAP is unavailable.

## Sample API Calls

### Predict

```bash
curl -X POST "http://127.0.0.1:8000/predict" ^
  -H "Content-Type: application/json" ^
  -d "{\"user_id\":\"123\",\"session_count\":2,\"last_active_days\":34,\"avg_session_time\":4.8,\"purchase_frequency\":0.2,\"support_tickets\":5}"
```

### Explain

```bash
curl -X POST "http://127.0.0.1:8000/explain" ^
  -H "Content-Type: application/json" ^
  -d "{\"user_id\":\"123\",\"session_count\":2,\"last_active_days\":34,\"avg_session_time\":4.8,\"purchase_frequency\":0.2,\"support_tickets\":5}"
```

### Insights

```bash
curl "http://127.0.0.1:8000/insights"
```

### Retrain with Real Data

```bash
curl -X POST "http://127.0.0.1:8000/retrain" ^
  -H "Content-Type: application/json" ^
  -d "{\"data_path\":\"C:\\\\path\\\\to\\\\real_churn_data.csv\",\"seed\":42}"
```

## Response Format Example

```json
{
  "user_id": "123",
  "churn_probability": 0.82,
  "risk_level": "HIGH",
  "explanation": "This user is likely to churn due to low engagement and prolonged inactivity...",
  "key_factors": ["last_active_days", "session_count", "support_tickets"]
}
```
