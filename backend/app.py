"""Digital Twin for Predictive Healthcare — Flask application entry point.

Security posture
----------------
* debug mode only when FLASK_DEBUG=1
* CORS restricted to ALLOWED_ORIGINS env (comma-separated)
* All routes use parameterised queries (delegated to twin.py / auth.py)
* Admin role is blocked from every clinical endpoint
* Device key allowed ONLY on POST /api/vitals/<pid>
* Patient provisioning (POST /api/patients) requires admin JWT
* Global error handler returns a plain {"error": "..."} JSON — never leaks stack trace
"""
from flask import Flask, jsonify, request, g
from flask_cors import CORS
from werkzeug.security import generate_password_hash
import os
import twin, auth
import reports as _reports

app = Flask(__name__)

# CORS: allow only origins listed in ALLOWED_ORIGINS env (comma-separated).
# Empty/unset -> no cross-origin access. Same-origin SPA served by Flask is unaffected.
_origins = [o.strip() for o in os.environ.get("ALLOWED_ORIGINS", "").split(",") if o.strip()]
CORS(app, origins=_origins or [])

twin.init_db()
auth.init_users()


# ---------- Global error handler: never leak internals ----------

@app.errorhandler(Exception)
def handle_exception(e):
    app.logger.exception("Unhandled exception")
    return jsonify(error="internal server error"), 500

@app.errorhandler(404)
def handle_404(e):
    return jsonify(error="not found"), 404

@app.errorhandler(405)
def handle_405(e):
    return jsonify(error="method not allowed"), 405


# ---------- Static ----------

@app.get("/")
def home():
    return app.send_static_file("index.html")


# ---------- Authentication ----------

@app.post("/api/login")
def login():
    b        = request.get_json() or {}
    username = b.get("username", "")
    r, err   = auth.login(username, b.get("password", ""))
    if err == "locked":
        auth.audit("login_fail_locked", "user", username,
                   username=username, role="?")
        return jsonify(error="too many attempts, wait 60 seconds"), 429
    if err:
        auth.audit("login_fail", "user", username,
                   username=username, role="?")
        return jsonify(error="wrong username or password"), 401
    # Set g.user so the audit helper picks up role and username
    g.user = r["user"]
    auth.audit("login_success", "user", username)
    return jsonify(r)


# ---------- Patient provisioning (admin JWT only; device key NOT allowed here) ----------

@app.post("/api/patients")
@auth.require(roles=["admin"])
def add_patient():
    data = request.get_json() or {}
    if not data.get("id"):
        return jsonify(error="id required"), 400
    twin.upsert_patient(data)
    auth.audit("patient_create", "patient", data["id"])
    return jsonify(ok=True)


# ---------- Patient list (patients/doctors; admin explicitly excluded) ----------

@app.get("/api/patients")
@auth.require(roles=["patient", "doctor"])
def patients():
    with twin.db() as c:
        rows = c.execute("SELECT * FROM patients").fetchall()
    out = []
    for r in rows:
        if not auth.can_see(r["id"]): continue
        s = twin.twin_state(r["id"])
        out.append({"id": r["id"], "name": r["name"], "age": r["age"],
                    "sex": r["sex"], "bmi": r["bmi"],
                    "latest": s["latest"], "risk_trend": s["risk_trend"]})
        # EHR is never sent to the browser
    return jsonify(out)


# ---------- Vitals ingest (IoT device key ONLY; all JWT roles blocked) ----------

@app.post("/api/vitals/<pid>")
@auth.require(roles=[], device_ok=True)   # roles=[] blocks every JWT role
def vitals(pid):
    data = request.get_json() or {}
    try:
        return jsonify(twin.ingest(pid, data))
    except KeyError:
        return jsonify(error="unknown patient"), 404
    except ValueError as e:
        return jsonify(error=str(e)), 400


# ---------- Clinical twin endpoints (patients/doctors only; admin blocked) ----------

@app.get("/api/patients/<pid>/twin")
@auth.require(roles=["patient", "doctor"])
def get_twin(pid):
    if not auth.can_see(pid):
        return jsonify(error="not allowed"), 403
    auth.audit("twin_view", "patient", pid)
    s = twin.twin_state(pid)
    return (jsonify(s), 200) if s else (jsonify(error="not found"), 404)


@app.get("/api/patients/<pid>/history")
@auth.require(roles=["patient", "doctor"])
def get_history(pid):
    if not auth.can_see(pid):
        return jsonify(error="not allowed"), 403
    # Validate n: must be a parseable integer; clamp to [1, 500]; 400 on bad input
    raw_n = request.args.get("n", "100")
    try:
        n = int(raw_n)
    except (ValueError, TypeError):
        return jsonify(error="n must be an integer between 1 and 500"), 400
    n = max(1, min(500, n))
    auth.audit("history_view", "patient", pid)
    return jsonify(twin.history(pid, n))


@app.get("/api/patients/<pid>/explain")
@auth.require(roles=["patient", "doctor"])
def get_explain(pid):
    if not auth.can_see(pid):
        return jsonify(error="not allowed"), 403
    auth.audit("explain", "patient", pid)
    r = twin.explain(pid)
    return (jsonify(r), 200) if r else (jsonify(error="no data yet"), 404)


@app.post("/api/patients/<pid>/whatif")   # clinical tool: doctors only (admin excluded by design)
@auth.require(roles=["doctor"])
def get_whatif(pid):
    if not auth.can_see(pid):
        return jsonify(error="not allowed"), 403
    auth.audit("whatif", "patient", pid)
    r = twin.whatif(pid, request.get_json() or {})
    return (jsonify(r), 200) if r else (jsonify(error="no data yet"), 404)


# ---------- Medical report management ----------

@app.post("/api/reports/upload")
@auth.require(roles=["patient", "doctor"])
def upload_report():
    return _reports.upload()


@app.get("/api/reports")
@auth.require(roles=["patient", "doctor"])
def list_reports():
    return _reports.list_reports()


@app.get("/api/reports/<report_id>")
@auth.require(roles=["patient", "doctor"])
def get_report(report_id):
    return _reports.get_report(report_id)


# ---------- Admin-only management endpoints (zero clinical data) ----------

@app.get("/api/admin/users")
@auth.require(roles=["admin"])
def admin_list_users():
    with twin.db() as c:
        rows = c.execute(
            "SELECT username, role, pid FROM users ORDER BY role, username"
        ).fetchall()
    return jsonify([dict(r) for r in rows])


@app.post("/api/admin/users")
@auth.require(roles=["admin"])
def admin_create_user():
    b        = request.get_json() or {}
    username = (b.get("username") or "").strip()
    password = b.get("password") or ""
    role     = (b.get("role")    or "").strip()
    pid      = (b.get("pid")     or "").strip() or None

    if not username or not password:
        return jsonify(error="username and password required"), 400
    if role not in ("admin", "doctor", "patient"):
        return jsonify(error="role must be admin, doctor, or patient"), 400
    if role == "patient" and not pid:
        return jsonify(error="pid required for patient role"), 400

    with twin.db() as c:
        if c.execute("SELECT 1 FROM users WHERE username=?", (username,)).fetchone():
            return jsonify(error="username already exists"), 409
        c.execute(
            "INSERT INTO users(username, pw, role, pid) VALUES(?,?,?,?)",
            (username, generate_password_hash(password), role, pid)
        )
    auth.audit("user_create", "user", username)
    return jsonify(ok=True), 201


@app.post("/api/admin/assign")
@auth.require(roles=["admin"])
def admin_assign():
    b      = request.get_json() or {}
    doctor = (b.get("doctor_username") or "").strip()
    pid    = (b.get("pid")             or "").strip()
    if not doctor or not pid:
        return jsonify(error="doctor_username and pid required"), 400
    with twin.db() as c:
        if not c.execute(
                "SELECT 1 FROM users WHERE username=? AND role='doctor'", (doctor,)
        ).fetchone():
            return jsonify(error="doctor not found"), 404
        if not c.execute("SELECT 1 FROM patients WHERE id=?", (pid,)).fetchone():
            return jsonify(error="patient not found"), 404
        c.execute(
            "INSERT OR IGNORE INTO doctor_patients(doctor_username, pid) VALUES(?,?)",
            (doctor, pid)
        )
    auth.audit("doctor_assign", "doctor_patient", f"{doctor}:{pid}")
    return jsonify(ok=True)


@app.get("/api/admin/audit")
@auth.require(roles=["admin"])
def admin_audit():
    try:
        limit = int(request.args.get("limit", 100))
        limit = max(1, min(1000, limit))
    except (ValueError, TypeError):
        return jsonify(error="limit must be an integer"), 400
    with twin.db() as c:
        rows = c.execute(
            "SELECT * FROM audit_logs ORDER BY ts DESC LIMIT ?", (limit,)
        ).fetchall()
    return jsonify([dict(r) for r in rows])


# ---------- Entry point ----------

if __name__ == "__main__":
    app.run(port=5000, debug=(os.environ.get("FLASK_DEBUG") == "1"))
