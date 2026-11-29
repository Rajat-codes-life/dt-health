import os, io, sys, tempfile
T = tempfile.mkdtemp()
os.environ.update(TWIN_DB=os.path.join(T, "t.db"), KEY_FILE=os.path.join(T, ".k"), UPLOAD_DIR=os.path.join(T, "up"),
                  SEED_DEMO="1", DEVICE_KEY="test-device")
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))
import sqlite3, pytest
import app as appmod, twin
C = appmod.app.test_client()
PDF = b"%PDF-1.4\n%test report\n"
GOOD = {"hr": 80, "spo2": 97, "sys_bp": 120, "dia_bp": 80, "temp": 36.8, "glucose": 100}
DEV = {"X-Device-Key": "test-device"}

def tok(u, p):
    r = C.post("/api/login", json={"username": u, "password": p}); assert r.status_code == 200, r.json
    return {"Authorization": "Bearer " + r.json["token"]}

def up(h, pid, name="r.pdf", data=PDF, mime="application/pdf", rtype="lab"):
    return C.post("/api/reports/upload", headers=h, content_type="multipart/form-data",
                  data={"pid": pid, "report_type": rtype, "file": (io.BytesIO(data), name, mime)})

def n_readings():
    with twin.db() as c: return c.execute("SELECT COUNT(*) FROM readings").fetchone()[0]

def test_T1_valid_login():
    r = C.post("/api/login", json={"username": "p001", "password": "patient123"})
    assert r.status_code == 200 and r.json["user"]["role"] == "patient"

def test_T2_invalid_login():
    r = C.post("/api/login", json={"username": "p001", "password": "nope"})
    assert r.status_code == 401 and "password" in r.json["error"] and "token" not in r.json

def test_T3_allowed_upload_and_roundtrip():
    h = tok("p001", "patient123"); r = up(h, "P001"); assert r.status_code == 201
    raw = open(os.path.join(os.environ["UPLOAD_DIR"], os.listdir(os.environ["UPLOAD_DIR"])[0]), "rb").read()
    assert PDF not in raw                                   # encrypted at rest
    assert C.get(f"/api/reports/{r.json['id']}", headers=h).data == PDF

def test_T4_bad_uploads_rejected():
    h = tok("p001", "patient123")
    assert up(h, "P001", "x.txt", b"hello", "text/plain").status_code == 400
    assert up(h, "P001", "x.pdf", b"not a pdf").status_code == 400          # magic bytes mismatch
    assert up(h, "P001", rtype="bogus").status_code == 400
    assert up(h, "P001", data=b"%PDF" + b"0" * (6 * 1024 * 1024)).status_code == 413

def test_T5_patient_cannot_read_other_patients_report():
    rid = up(tok("p001", "patient123"), "P001").json["id"]
    h2 = tok("p002", "patient123")
    assert C.get(f"/api/reports/{rid}", headers=h2).status_code == 404
    assert up(h2, "P001").status_code == 403
    assert C.get("/api/reports?pid=P001", headers=h2).status_code == 403

def test_T6_assigned_doctor_views_report():
    rid = up(tok("p001", "patient123"), "P001").json["id"]
    r = C.get(f"/api/reports/{rid}", headers=tok("drsingh", "doctor123"))
    assert r.status_code == 200 and r.data == PDF

def test_T7_prediction_valid_vitals():
    r = C.post("/api/vitals/P001", json=GOOD, headers=DEV)
    assert r.status_code == 200 and 0 <= r.json["risk"] <= 1
    assert C.get("/api/patients/P001/twin", headers=tok("p001", "patient123")).json["latest"]["risk"] == r.json["risk"]

def test_T8_missing_or_bad_vitals_rejected():
    before = n_readings()
    bad = {k: v for k, v in GOOD.items() if k != "glucose"}
    assert C.post("/api/vitals/P001", json=bad, headers=DEV).status_code == 400
    assert C.post("/api/vitals/P001", json={**GOOD, "hr": "x"}, headers=DEV).status_code == 400
    assert C.post("/api/vitals/P001", json={**GOOD, "spo2": 500}, headers=DEV).status_code == 400
    assert n_readings() == before
    assert C.post("/api/vitals/P001", json=GOOD).status_code == 401           # no device key

def test_T9_db_failure_is_controlled(monkeypatch):
    h = tok("p001", "patient123")
    def boom(): raise sqlite3.OperationalError("unable to open /secret/path/twin.db")
    monkeypatch.setattr(twin, "db", boom)
    r = C.get("/api/patients", headers=h)
    assert r.status_code == 500 and "secret" not in r.get_data(as_text=True) and "sqlite" not in r.get_data(as_text=True).lower()

def test_unassigned_doctor_denied():
    rid = up(tok("p001", "patient123"), "P001").json["id"]
    a = tok("admin", "admin123")
    assert C.post("/api/admin/users", headers=a, json={"username": "drjones", "password": "longpass1", "role": "doctor"}).status_code == 201
    d = tok("drjones", "longpass1")
    assert C.get("/api/patients/P001/twin", headers=d).status_code == 403
    assert C.get(f"/api/reports/{rid}", headers=d).status_code == 404
    assert C.get("/api/patients", headers=d).json == []
    assert C.post("/api/admin/assign", headers=a, json={"doctor": "drjones", "pid": "P001"}).status_code == 200
    assert C.get("/api/patients/P001/twin", headers=d).status_code == 200

def test_admin_has_no_clinical_access():
    a = tok("admin", "admin123")
    for path in ("/api/patients", "/api/patients/P001/twin", "/api/patients/P001/history", "/api/reports?pid=P001"):
        assert C.get(path, headers=a).status_code == 403, path
    assert C.post("/api/patients/P001/whatif", headers=a, json={}).status_code == 403
    assert C.get("/api/admin/audit", headers=a).status_code == 200
    assert C.get("/api/admin/users", headers=tok("p001", "patient123")).status_code == 403

def test_patient_cannot_whatif_and_history_validation():
    h = tok("p001", "patient123")
    assert C.post("/api/patients/P001/whatif", headers=h, json={}).status_code == 403
    assert C.get("/api/patients/P001/history?n=abc", headers=h).status_code == 400
    assert C.get("/api/patients/P002/history", headers=h).status_code == 403

def test_device_key_only_for_vitals():
    assert C.post("/api/patients", headers=DEV, json={"id": "PX", "age": 40, "sex": 1}).status_code == 401

def test_audit_records_actions():
    d = tok("drsingh", "doctor123"); C.get("/api/patients/P001/twin", headers=d)
    log = C.get("/api/admin/audit?limit=200", headers=tok("admin", "admin123")).json
    assert {"login_ok", "login_fail", "view_twin", "report_upload", "create_user"} <= {x["action"] for x in log}

def test_zz_lockout_after_5_failures():
    for _ in range(5): C.post("/api/login", json={"username": "p004", "password": "bad"})
    assert C.post("/api/login", json={"username": "p004", "password": "patient123"}).status_code == 429
    with twin.db() as c: assert c.execute("SELECT count FROM login_attempts WHERE username='p004'").fetchone()[0] == 5   # persisted in DB
