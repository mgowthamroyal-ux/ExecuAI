"""Role-based access control enforced in the data-access layer + security logging + auth."""
from __future__ import annotations
import csv, hashlib, hmac, json, os, secrets, threading, time
from datetime import datetime
from pathlib import Path
import pandas as pd
from services import db
ROOT = Path(__file__).resolve().parents[1]; LOGS = ROOT / "logs"; _L = threading.RLock()
PRIORITY = ["revenue","gross_margin_pct","ebitda_margin_pct","cash_balance","arr","win_rate_pct","bookings","cac","roas","on_time_delivery_pct","defect_rate_pct","attrition_pct","enps","nps","churn_pct"]
RULES = {"CEO": dict(domains="*"), "Admin": dict(domains="*"),
    "CFO": dict(domains=["finance"], extra=["cost_per_unit", "cac"]), "CMO": dict(domains=["marketing", "sales"]),
    "COO": dict(domains=["operations", "customer"]), "CHRO": dict(domains=["hr"]),
    "Board": dict(domains=[], extra=PRIORITY), "Analyst": dict(domains=["sales", "marketing", "operations", "hr", "customer"], extra=["revenue"])}
ADMIN_ONLY = {"Admin"}
def allowed_kpis(role):
    r = RULES.get(role)
    if r is None: return []
    return [k for k, m in db.metrics().items() if r["domains"] == "*" or m["owner_domain"] in r["domains"] or k in r.get("extra", [])]
def can_access(role, kpi): return kpi in allowed_kpis(role)
def priority_for(role, n=15):
    a = allowed_kpis(role); p = [k for k in PRIORITY if k in a]
    return (p + [k for k in a if k not in p])[:n]
def _log(name, header, row):
    LOGS.mkdir(exist_ok=True); f = LOGS / name
    with _L:
        new = not f.exists()
        with open(f, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); new and w.writerow(header); w.writerow(row)
def log_security(user, role, action, resource, decision, reason=""):
    _log("security_log.csv", ["timestamp","user","role","action","resource","decision","reason"], [datetime.utcnow().isoformat(), user, role, action, resource, decision, reason])
def log_audit(user, role, action, detail=""):
    _log("audit_log.csv", ["timestamp","user","role","action","detail"], [datetime.utcnow().isoformat(), user, role, action, str(detail)[:300]])
def log_genai(role, purpose, mode, prompt, output, error=""):
    _log("genai_log.csv", ["timestamp","role","purpose","mode","prompt","output","error"], [datetime.utcnow().isoformat(), role, purpose, mode, str(prompt)[:500], str(output)[:800], error])
def require(role, kpi, user="system", action="read_kpi"):
    ok = can_access(role, kpi); log_security(user, role, action, kpi, "ALLOW" if ok else "DENY", "" if ok else "kpi outside role scope")
    if not ok: raise PermissionError(f"Role {role} is not authorised to access '{kpi}'")
def series(role, kpi, grain="day", user="system"):
    require(role, kpi, user); return db.series(kpi, grain)
def _hash_password(password: str, salt_hex: str | None = None) -> tuple[str, str]:
    salt = salt_hex or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), 200_000).hex()
    return salt, digest
def _ensure_users_file() -> Path:
    users_path = ROOT / "config/users.json"
    if users_path.exists():
        return users_path
    with _L:
        if users_path.exists():
            return users_path
        users_path.parent.mkdir(parents=True, exist_ok=True)
        env_raw = os.getenv("EXECUAI_USERS_JSON", "").strip()
        if env_raw:
            users_path.write_text(json.dumps(json.loads(env_raw), indent=2) + "\n", encoding="utf-8")
            return users_path
        demo_pw = os.getenv("EXECUAI_DEMO_PASSWORD", "ExecuAI@Demo1")
        seed_roles = {"ceo": "CEO", "cfo": "CFO", "cmo": "CMO", "coo": "COO", "chro": "CHRO", "board": "Board", "analyst": "Analyst", "admin": "Admin"}
        users = {}
        for uname, rname in seed_roles.items():
            salt, digest = _hash_password(demo_pw)
            users[uname] = {"role": rname, "salt": salt, "hash": digest}
        users_path.write_text(json.dumps(users, indent=2) + "\n", encoding="utf-8")
        return users_path
def authenticate(username, password):
    u = json.loads(_ensure_users_file().read_text(encoding="utf-8")).get((username or "").strip().lower())
    ok = bool(u) and hmac.compare_digest(_hash_password(password, u["salt"])[1], u["hash"])
    log_security(username, u["role"] if u else "?", "login", "session", "ALLOW" if ok else "DENY"); return u["role"] if ok else None
def change_password(username: str, current_password: str, new_password: str, confirm_password: str | None = None) -> tuple[bool, str]:
    uname = (username or "").strip().lower(); users_path = _ensure_users_file()
    err = None; role = "?"
    with _L:
        users = json.loads(users_path.read_text()); u = users.get(uname)
        if not u:
            err = ("unknown user", "Account not found.")
        else:
            role = u["role"]
            if not current_password or not hmac.compare_digest(_hash_password(current_password, u["salt"])[1], u["hash"]):
                err = ("invalid current password", "Current password is incorrect.")
            elif not new_password or len(new_password) < 8:
                return False, "New password must be at least 8 characters."
            elif confirm_password is not None and new_password != confirm_password:
                return False, "New password and confirmation do not match."
            elif new_password == current_password:
                return False, "New password must be different from current password."
            else:
                salt, digest = _hash_password(new_password)
                users[uname] = {"role": role, "salt": salt, "hash": digest}
                users_path.write_text(json.dumps(users, indent=2) + "\n")
    if err:
        log_security(uname or username, role, "change_password", "users.json", "DENY", err[0])
        return False, err[1]
    log_security(uname, role, "change_password", "users.json", "ALLOW", "password updated")
    log_audit(uname, role, "password_changed", f"account={uname}")
    return True, "Password updated securely."
def role_frames(role):
    """Role-scoped long tables registered into an isolated DuckDB connection: the only data a role's SQL can see."""
    return _frames(role, db.data_version())
import functools
@functools.lru_cache(maxsize=32)
def _frames(role, ver):
    d, m = [], []
    for k in allowed_kpis(role):
        meta = db.metrics()[k]
        s = db.series(k, "day").rename(columns={"period": "date"}); s["kpi"] = k; s["display_name"] = meta["display_name"]; s["domain"] = meta["owner_domain"]; s["unit"] = meta["unit"]; d.append(s)
        s = db.series(k, "month").rename(columns={"period": "month"}); s["kpi"] = k; s["display_name"] = meta["display_name"]; s["domain"] = meta["owner_domain"]; s["unit"] = meta["unit"]; m.append(s)
    cols = ["kpi","display_name","domain","unit","value"]
    return (pd.concat(d)[["date"] + cols] if d else pd.DataFrame(columns=["date"] + cols)), (pd.concat(m)[["month"] + cols] if m else pd.DataFrame(columns=["month"] + cols))
