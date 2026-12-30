# Cardiac Nexus Web Application

A React + Vite frontend with a FastAPI backend for the proposed Cardiac Nexus multimodal cardiovascular-AI workflow.

## Critical disclaimer

This is a **research user-interface demonstration**. The API generates deterministic simulated outputs only; it does not read or interpret uploaded ECG/MRI data and includes no trained model. It is not clinically validated and must not be used for diagnosis, prognosis, treatment, or patient care.

## Database Requirement

Cardiac Nexus requires **PostgreSQL** for database persistence. SQLite is completely disabled and not supported.

Set the `DATABASE_URL` environment variable before starting the backend:

```powershell
$env:DATABASE_URL="postgresql://postgres:password@localhost:5432/cardiac_nexus"
```

## Start the backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:DATABASE_URL="postgresql://postgres:password@localhost:5432/cardiac_nexus"
uvicorn main:app --reload --port 8000
```

## Start the frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open the local URL shown by Vite (normally `http://localhost:5173`). The frontend proxies `/api` calls to FastAPI at port 8000.

## Included workflow

- Public research-product landing page
- Auth-style dashboard shell
- Firebase Authentication (Google Sign-In & Email/Password reset)
- Separate ECG and MRI upload experiences and structured health-profile form
- Animated representation of preprocessing → feature extraction → late fusion → prediction → explainability
- Simulated multimodal risk result, modality contribution chart, SHAP-style factors, and result views
- Downloadable AI-assisted analysis report
- PostgreSQL persistence for user profiles, patients, assessments, predictions, reports, and audit logs

## Connecting real models

Replace the demo logic in `backend/main.py` with validated preprocessing and inference services. A real implementation needs model evaluation and calibration, patient-data privacy/security safeguards, access controls, audit logging, clinical oversight, and appropriate regulatory review before any clinical use.

