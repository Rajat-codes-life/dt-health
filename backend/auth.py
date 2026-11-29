"""Authentication + role-based access control.

 - Users log in with username/password -> JWT (8h). Roles: admin, doctor, patient.
 - IoT devices/simulator authenticate with an API key (header X-Device-Key, env DEVICE_KEY).
 - Passwords stored as salted hashes; 5 wrong logins -> 60 s lockout.
 - Login lockout is stored in the login_attempts SQLite table so it survives
   restarts and multiple workers (replaces the previous in-memory dict).
 - DEVICE_KEY must come from env; there is no hard-coded default in production mode.
 - Demo users are seeded only when env SEED_DEMO=1.

Role access rules (enforced by can_see()):
  patient -> own pid only
  doctor  -> pids listed in doctor_patients for their username
  admin   -> NO clinical data (twin / history / explain / whatif / reports)
  device  -> passes (vitals ingest only; restricted by the decorator on the route)
"""
import os, time, hmac, hashlib, functools, jwt
from flask import request, jsonify, g
from werkzeug.security import generate_password_hash, check_password_hash
import twin
from crypto import KEY

# JWT secret: prefer explicit env var; fall back to key derived from Fernet key (existing behaviour)
JWT_SECRET = os.environ.get("JWT_SECRET") or hashlib.sha256(KEY + b"jwt").hexdigest()

_FLASK_DEBUG = os.environ.get("FLASK_DEBUG", "0") == "1"

# Device key: must be set in env. In production mode, refusing to start without it prevents
# accidentally shipping with a known-weak default.
DEVICE_KEY = os.environ.get("DEVICE_KEY", "")
if not DEVICE_KEY:
    if not _FLASK_DEBUG:
        raise RuntimeError(
            "DEVICE_KEY env variable must be set in production mode. "
            "Start with FLASK_DEBUG=1 for local development."
        )
    DEVICE_KEY = "dev-device-key"   # used ONLY when FLASK_DEBUG=1

DEMO_USERS = [  # CHANGE THESE for anything beyond a demo
    ("admin",   "admin123",   "admin",   None),
    ("drsingh", "doctor123",  "doctor",  None),
    ("p001",    "patient123", "patient", "P001"),
    ("p002",    "patient123", "patient", "P002"),
    ("p003",    "patient123", "patient", "P003"),
    ("p004",    "patient123", "patient", "P004"),
]


def init_users():
    with twin.db() as c:
        c.execute(
            "CREATE TABLE IF NOT EXISTS users"
            "(username TEXT PRIMARY KEY, pw TEXT, role TEXT, pid TEXT)"
        )
        # Seed demo users ONLY when explicitly requested via env (never in production by default)
        if os.environ.get("SEED_DEMO") == "1":
            if not c.execute("SELECT 1 FROM users LIMIT 1").fetchone():
                for u, pw, role, pid in DEMO_USERS:
                    c.execute(
                        "INSERT INTO users VALUES(?,?,?,?)",
                        (u, generate_password_hash(pw), role, pid)
                    )


# ---------- Login-lockout helpers (SQLite-backed) ----------

def _get_lockout(username: str):
    """Return (fail_count, locked_until) for the given username. (0, 0) if no record."""
    with twin.db() as c:
        row = c.execute(
            "SELECT fail_count, locked_until FROM login_attempts WHERE username=?",
            (username,)
        ).fetchone()
    return (row["fail_count"], row["locked_until"]) if row else (0, 0)


def _record_fail(username: str):
    """Increment fail_count; set locked_until when it reaches 5."""
    locked_at = time.time() + 60
    with twin.db() as c:
        # Upsert: insert on first failure, update on subsequent ones.
        # In SQLite UPSERT, bare column references in DO UPDATE refer to the OLD (existing) values.
        c.execute("""
            INSERT INTO login_attempts(username, fail_count, locked_until)
                VALUES (?, 1, 0)
            ON CONFLICT(username) DO UPDATE SET
                fail_count   = fail_count + 1,
                locked_until = CASE WHEN fail_count + 1 >= 5 THEN ? ELSE locked_until END
        """, (username, locked_at))


def _clear_lockout(username: str):
    with twin.db() as c:
        c.execute("DELETE FROM login_attempts WHERE username=?", (username,))


# ---------- Login ----------

def login(username: str, password: str):
    fail_count, locked_until = _get_lockout(username)
    if time.time() < locked_until:
        return None, "locked"
    with twin.db() as c:
        u = c.execute(
            "SELECT * FROM users WHERE username=?", (username,)
        ).fetchone()
    if not u or not check_password_hash(u["pw"], password or ""):
        _record_fail(username)
        return None, "bad"
    _clear_lockout(username)
    tok = jwt.encode(
        {"sub": u["username"], "role": u["role"], "pid": u["pid"],
         "exp": int(time.time()) + 8 * 3600},
        JWT_SECRET, algorithm="HS256"
    )
    return {"token": tok,
            "user": {"username": u["username"], "role": u["role"], "pid": u["pid"]}}, None


# ---------- Decorators ----------

def require(roles=None, device_ok=False):
    """Authenticate the request via JWT or (optionally) X-Device-Key header.

    roles=None  -> any authenticated user allowed.
    roles=[]    -> no JWT role passes (device key only, when device_ok=True).
    roles=[...] -> only listed roles pass.
    """
    def deco(fn):
        @functools.wraps(fn)
        def wrap(*a, **k):
            # Device key path (highest priority, checked before JWT)
            if device_ok and hmac.compare_digest(
                    request.headers.get("X-Device-Key", ""), DEVICE_KEY):
                g.user = {"role": "device", "pid": None, "username": "__device__"}
                return fn(*a, **k)
            # JWT path
            h = request.headers.get("Authorization", "")
            if not h.startswith("Bearer "):
                return jsonify(error="login required"), 401
            try:
                p = jwt.decode(h[7:], JWT_SECRET, algorithms=["HS256"])
            except jwt.PyJWTError:
                return jsonify(error="invalid or expired token"), 401
            g.user = {"username": p["sub"], "role": p["role"], "pid": p["pid"]}
            if roles is not None and g.user["role"] not in roles:
                return jsonify(error="not allowed for your role"), 403
            return fn(*a, **k)
        return wrap
    return deco


# ---------- Access control ----------

def can_see(pid: str) -> bool:
    """Return True if the current user may access clinical data for pid.

    patient -> own pid only
    doctor  -> assigned patients only (doctor_patients table)
    admin   -> NEVER (admin has management-only access; no clinical data)
    device  -> always (for vitals ingest; device role is restricted by route decorator)
    """
    role = g.user.get("role")
    if role == "device":
        return True
    if role == "admin":
        return False   # admin has zero clinical data access by design
    if role == "patient":
        return g.user.get("pid") == pid
    if role == "doctor":
        with twin.db() as c:
            row = c.execute(
                "SELECT 1 FROM doctor_patients WHERE doctor_username=? AND pid=?",
                (g.user["username"], pid)
            ).fetchone()
        return row is not None
    return False


# ---------- Audit log ----------

def audit(action: str, entity_type: str = "", entity_id: str = "",
          username: str = None, role: str = None):
    """Write one audit-log row. Never raises — a failed audit must not break the request."""
    try:
        u = getattr(g, "user", {}) or {}
        with twin.db() as c:
            c.execute(
                "INSERT INTO audit_logs"
                "(ts, username, role, action, entity_type, entity_id, ip)"
                " VALUES(?,?,?,?,?,?,?)",
                (time.time(),
                 username or u.get("username", "anonymous"),
                 role    or u.get("role",     "?"),
                 action, entity_type, str(entity_id),
                 request.remote_addr or "")
            )
    except Exception:
        pass   # audit failure must never break the request
