# Lung Cancer Detection - React + FastAPI

## Prerequisites
- Python 3.10/3.11 (with virtualenv)
- Node.js 18+

## Backend (FastAPI)

Files: `backend/main.py`, `backend/requirements.txt`

1. Create and activate a virtual environment
```bash
python -m venv .venv
. .venv/Scripts/activate  # Windows PowerShell
```
2. Install dependencies
```bash
pip install -r backend/requirements.txt
```
3. Place model and data in the project root (already present):
- `best_model.h5`
- `history_head.pkl` (optional)
- `history_ft.pkl` (optional)
- `test_predictions_aligned.csv` (optional)

4. Run the API
```bash
python backend/main.py
# Serves on http://localhost:8000
```

Endpoints:
- `GET /health`
- `POST /predict` (multipart form with `file`)
- `GET /training-history`
- `GET /test-metrics`

## Frontend (Vite + React + TS)

1. Install dependencies
```bash
cd frontend
npm install
```
2. Configure API base URL as needed (default `http://localhost:8000`). Create `.env.local` to override:
```bash
VITE_API_BASE_URL=http://localhost:8000
```
3. Start the dev server
```bash
npm run dev
```
Open the printed URL (usually `http://localhost:5173`).

## Notes
- The frontend provides image upload for predictions, training curves, and confusion matrix + per-class accuracy visualizations.
- If optional files are missing, the UI will still load with empty charts.
