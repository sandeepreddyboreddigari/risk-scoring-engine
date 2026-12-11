# Real-Time Fraud & Risk Scoring Engine

A hybrid **Rule Engine + Machine Learning** backend microservice built with **FastAPI**, **Scikit-learn**, **SQLite**, and a pure-Python **Streamlit** analytics dashboard.

## Project Structure
- `train_model.py` – Generates synthetic transaction data, trains a Random Forest classifier, and saves `model.joblib`.
- `rules.py` – Configurable deterministic business rules returning a score and explainable reason codes.
- `database.py` – SQLite audit logging and SQL analytics queries.
- `app.py` – FastAPI server exposing `/score`, `/history`, `/stats`, and `/health`.
- `dashboard.py` – Interactive Streamlit simulator & live SQL dashboard.

## Quick Start (Mac Terminal)

1. **Create & activate a virtual environment:**
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Train the ML model:**
   ```bash
   python train_model.py
   ```

3. **Start the FastAPI Engine (Terminal 1):**
   ```bash
   uvicorn app:app --reload
   ```
   Open `http://127.0.0.1:8000/docs` to test the API in Swagger UI.

4. **Start the Streamlit Dashboard (Terminal 2):**
   ```bash
   streamlit run dashboard.py
   ```
