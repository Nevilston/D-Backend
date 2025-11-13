# DEOSTON Backend

FastAPI service that simulates a 5G gNodeB link-adaptation loop with configurable radio parameters, synthetic UE telemetry, on-demand training, and live WebSocket updates for visualization clients.

## Prerequisites

- Python 3.10+
- Optional: virtual environment (kept under version control on purpose, so create it wherever you prefer if you do not want to commit it).

## Getting Started

```bash
python3 -m venv venv          # or reuse any existing interpreter
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload
```

The API starts on `http://127.0.0.1:8000`. Swagger docs live at `/docs`.

## Key Endpoints

- `GET /` — health probe plus a quick list of control routes.
- `GET /params` & `POST /params` — inspect or update simulation parameters (windows, tick interval, OLLA tuning, etc.).
- `POST /toggle_ml/{ue_id}` — enable/disable ML-driven link adaptation per UE.
- `POST /pause`, `/resume`, `/reset` — control the main simulation loop.
- `GET /snapshot` — download the latest telemetry rows as CSV for offline analysis.
- `POST /train` & `GET /train/status` — upload a CSV snapshot to retrain the logistic regression job and monitor progress.
- `GET /ws` — persistent WebSocket feed for live stats dashboards.

## Development Notes

- Generated CSVs land inside the `artifacts/` folder (already ignored).
- `.gitignore` deliberately **does not** exclude `venv/`; delete or move your environment if you don't want to commit it.
- Update `requirements.txt` whenever dependencies change and re-run `pip install -r requirements.txt`.
