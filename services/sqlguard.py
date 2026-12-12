"""Secure read-only SQL: validation + execution against role-scoped views only."""
import re, duckdb, pandas as pd
from services import rbac
APPROVED = {"kpi_daily", "kpi_monthly"}; ROW_LIMIT = 500
BAD = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|copy|pragma|install|load|export|import|call|set|truncate|replace|read_\w+|glob|httpfs|system|exec|shell|getenv|current_setting|duckdb_\w+|information_schema|pg_\w+|sqlite_\w+)\b", re.I)
def validate(sql: str):
    s = sql.strip().rstrip(";").strip()
    if not s: raise ValueError("Empty query")
    if ";" in s: raise ValueError("Multiple statements are not allowed")
    if "--" in s or "/*" in s: raise ValueError("Comments are not allowed")
    if not re.match(r"^(select|with)\b", s, re.I): raise ValueError("Only SELECT queries are allowed")
    if BAD.search(s): raise ValueError(f"Unsafe keyword/function detected: {BAD.search(s).group(0)}")
    if re.search(r"['\"][^'\"]*[/\\][^'\"]*['\"]", s) and re.search(r"\.(csv|parquet|json|db)\b|/", s): raise ValueError("External file access is not allowed")
    ctes = set(x.lower() for x in re.findall(r"\b(\w+)\s+as\s*\(", s, re.I))
    for t in re.findall(r"\b(?:from|join)\s+([\w\.\"]+)", s, re.I):
        t = t.strip('"').lower()
        if t not in APPROVED and t not in ctes: raise ValueError(f"Table '{t}' is not approved (use {sorted(APPROVED)})")
    return s
def run(role, sql, user="system"):
    try: s = validate(sql)
    except ValueError as e:
        rbac.log_security(user, role, "sql", sql[:200], "DENY", str(e)); raise
    d, m = rbac.role_frames(role); c = duckdb.connect(":memory:")
    try:
        c.register("kpi_daily", d); c.register("kpi_monthly", m)
        df = c.execute(f"SELECT * FROM ({s}) LIMIT {ROW_LIMIT}").df()
    finally: c.close()
    rbac.log_security(user, role, "sql", sql[:200], "ALLOW", f"rows={len(df)}"); return df
