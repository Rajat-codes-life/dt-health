# Digital Twin for Predictive Healthcare

Flask + SQLite digital twin: live IoT vitals, edge rules + cloud ML (Random Forest risk, Isolation Forest anomaly),
exact Shapley explanations, what-if simulation, role-based portals (patient / doctor / admin), encrypted medical-report storage.

## Layout
`backend/` app, auth, reports, twin, crypto, edge, static/index.html | `ml/` train.py, data, models | `simulator/` fake wearables | `tests/` pytest

## Run (demo)
```
pip install -r requirements.txt
# Windows PowerShell: $env:SEED_DEMO="1"   |   Linux/macOS: export SEED_DEMO=1
python backend/app.py            # http://localhost:5000
python simulator/simulator.py    # second terminal, streams vitals
cd tests && python -m pytest -q
```
Demo logins (only with SEED_DEMO=1): admin/admin123, drsingh/doctor123, p001..p004/patient123.

## Environment variables
| Variable | Purpose |
|---|---|
| SEED_DEMO=1 | create demo users, patients, doctor assignments, default device key. Never in production |
| JWT_SECRET | JWT signing secret (default derived from the Fernet key) |
| DEVICE_KEY | API key for IoT devices (devices disabled if unset and not seeding) |
| ALLOWED_ORIGINS | comma-separated CORS origins (no CORS if unset) |
| FLASK_DEBUG=1 | debug mode, development only |
| KEY_FILE | path of the Fernet key (default backend/.secret_key). Keep it out of git; losing it makes encrypted data unreadable |
| TWIN_DB, UPLOAD_DIR | override database path and report storage folder |

Production: use gunicorn behind an HTTPS reverse proxy.

## Access rules
patient: own data and reports | doctor: assigned patients only (what-if is doctor-only) | admin: users, assignments, audit log, NO clinical data | device key: POST /api/vitals/<pid> only.

## Routes
| Method | Route | Access |
|---|---|---|
| POST | /api/login | public (5 failures = 60 s lockout, stored in DB) |
| GET, POST | /api/patients | patient/doctor list; POST admin |
| POST | /api/vitals/<pid> | device key |
| GET | /api/patients/<pid>/twin, /history, /explain | patient (own), doctor (assigned) |
| POST | /api/patients/<pid>/whatif | doctor (assigned) |
| POST | /api/reports/upload | patient (own), doctor (assigned) |
| GET | /api/reports?pid=, /api/reports/<id> | same; 404 if not permitted |
| GET, POST | /api/admin/users | admin |
| POST | /api/admin/assign | admin |
| GET | /api/admin/audit?limit= | admin |

## Database tables (SQLite)
users, patients (EHR encrypted), readings, alerts, doctor_patients, reports, audit_logs, login_attempts

## Notes
- Reports are stored and viewed only; they never feed the ML model.
- Models were saved with scikit-learn 1.8.0 (pinned). Retrain with `python ml/train.py` if you change versions.
- Risk output is decision support, not a diagnosis.
