"""Medical report management: upload, store (Fernet-encrypted), list, download.

IMPORTANT: Uploaded reports are stored and viewable ONLY.  They do NOT feed any
ML model — no features are extracted from them and they are NEVER passed to the
RandomForest heart-disease classifier or the IsolationForest anomaly detector.
The ML pipeline reads only from the readings table (IoT vitals) and the patients
table (EHR fields). Reports live in a separate table and a separate encrypted
file store.
"""
import os, uuid, time, io
from flask import request, jsonify, g, send_file
import twin, auth
from crypto import KEY
from cryptography.fernet import Fernet

# Reuse the same Fernet key that protects EHR fields
_fernet = Fernet(KEY)

# Store reports OUTSIDE the static/ directory so they cannot be served directly.
# Override with env REPORTS_DIR (used by tests to redirect to a temp folder).
REPORT_DIR = os.environ.get(
    "REPORTS_DIR",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "reports_store")
)
os.makedirs(REPORT_DIR, exist_ok=True)

ALLOWED_EXTENSIONS = {"pdf", "png", "jpg", "jpeg"}
ALLOWED_TYPES      = {"lab", "imaging", "prescription", "other"}
MAX_SIZE           = 5 * 1024 * 1024   # 5 MB

# Magic-byte prefixes for each allowed extension (guards against renamed executables)
_MAGIC = {
    "pdf":  b"%PDF",
    "png":  b"\x89PNG",
    "jpg":  b"\xff\xd8\xff",
    "jpeg": b"\xff\xd8\xff",
}
_MIME_MAP = {
    "pdf":  "application/pdf",
    "png":  "image/png",
    "jpg":  "image/jpeg",
    "jpeg": "image/jpeg",
}


def _ext(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def upload():
    """POST /api/reports/upload multipart handler.

    Patients may upload only for their own pid.
    Doctors may upload for any of their assigned patients.
    Files are Fernet-encrypted before writing to REPORT_DIR.

    NOTE: This function does NOT extract features from the file content and does
    NOT call risk_of(), the RandomForest, or the IsolationForest. The report is
    stored and viewable only.
    """
    pid    = (request.form.get("pid")         or "").strip()
    rtype  = (request.form.get("report_type") or "").strip()
    fobj   = request.files.get("file")

    if not pid:
        return jsonify(error="pid required"), 400
    if rtype not in ALLOWED_TYPES:
        return jsonify(error=f"report_type must be one of {sorted(ALLOWED_TYPES)}"), 400
    if not fobj or not fobj.filename:
        return jsonify(error="file required"), 400

    ext = _ext(fobj.filename)
    if ext not in ALLOWED_EXTENSIONS:
        return jsonify(error=f"file extension not allowed; accepted: {sorted(ALLOWED_EXTENSIONS)}"), 400

    raw = fobj.read()

    if len(raw) > MAX_SIZE:
        return jsonify(error=f"file too large; maximum {MAX_SIZE // 1024 // 1024} MB"), 413

    # Magic-bytes: actual file content must match the declared extension
    expected_magic = _MAGIC.get(ext, b"")
    if expected_magic and not raw.startswith(expected_magic):
        return jsonify(error="file content does not match the declared extension"), 400

    # Authorization: patients upload only for own pid; doctors for assigned patients
    if not auth.can_see(pid):
        return jsonify(error="not allowed for this patient"), 403

    # Store encrypted on disk
    report_id   = str(uuid.uuid4())
    stored_name = report_id + "." + ext + ".enc"
    path        = os.path.join(REPORT_DIR, stored_name)
    with open(path, "wb") as f:
        f.write(_fernet.encrypt(raw))

    # Persist metadata in DB (no ML features extracted from the file)
    with twin.db() as c:
        c.execute(
            "INSERT INTO reports"
            "(id, pid, report_type, original_name, stored_name, mime, size, uploaded_by, ts)"
            " VALUES(?,?,?,?,?,?,?,?,?)",
            (report_id, pid, rtype, fobj.filename, stored_name,
             _MIME_MAP[ext], len(raw), g.user.get("username", ""), time.time())
        )

    auth.audit("report_upload", "report", report_id)
    return jsonify(id=report_id, ok=True), 201


def list_reports():
    """GET /api/reports?pid= handler."""
    pid = (request.args.get("pid") or "").strip()
    if not pid:
        return jsonify(error="pid required"), 400
    if not auth.can_see(pid):
        return jsonify(error="not allowed for this patient"), 403
    with twin.db() as c:
        rows = c.execute(
            "SELECT id, pid, report_type, original_name, mime, size, uploaded_by, ts"
            " FROM reports WHERE pid=? ORDER BY ts DESC",
            (pid,)
        ).fetchall()
    return jsonify([dict(r) for r in rows])


def get_report(report_id: str):
    """GET /api/reports/<id> handler: decrypt and stream.

    Returns 404 whether the report is absent OR the caller cannot see it.
    This avoids leaking existence of records to unauthorized callers.
    """
    with twin.db() as c:
        r = c.execute("SELECT * FROM reports WHERE id=?", (report_id,)).fetchone()

    # 404 for both not-found and forbidden (no existence leak)
    if not r or not auth.can_see(r["pid"]):
        return jsonify(error="not found"), 404

    path = os.path.join(REPORT_DIR, r["stored_name"])
    if not os.path.exists(path):
        return jsonify(error="not found"), 404

    with open(path, "rb") as f:
        encrypted = f.read()

    try:
        decrypted = _fernet.decrypt(encrypted)
    except Exception:
        return jsonify(error="report file is corrupt"), 500

    auth.audit("report_download", "report", report_id)
    return send_file(
        io.BytesIO(decrypted),
        mimetype=r["mime"],
        as_attachment=True,
        download_name=r["original_name"],
    )
