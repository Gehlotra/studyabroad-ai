"""
Database layer.

- On Azure: connects to Azure SQL Database using the settings
  AZURE_SQL_SERVER, AZURE_SQL_DATABASE, AZURE_SQL_USER, AZURE_SQL_PASSWORD
  (set them in App Service -> Settings -> Environment variables).
- On your own computer (no settings): uses a local SQLite file, data/local.db,
  so you can test the app without Azure.
"""
import calendar
import os
import time
from pathlib import Path

import pandas as pd
import streamlit as st
from sqlalchemy import (Column, Date, Float, Integer, MetaData, String, Table,
                        create_engine, delete, func, inspect, select)
from sqlalchemy.engine import URL

ROOT = Path(__file__).resolve().parent.parent
metadata = MetaData()
# "sa_" prefix keeps these tables separate from older tables already in the database

students = Table(
    "sa_students", metadata,
    Column("STUDENT_ID", Integer, primary_key=True, autoincrement=False),
    Column("AGE_RANGE", String(10)),
    Column("YEAR_IN_SCHOOL", String(20)),
    Column("MAJOR", String(40)),
    Column("GPA_RANGE", String(10)),
    Column("BUDGET_RANGE", String(20)),
    Column("HOME_REGION", String(20)),
    Column("FIRST_GEN", String(1)),
    Column("PREMIUM_MEMBER", String(1)),
    Column("SIGNUP_DATE", Date),
)

programs = Table(
    "sa_programs", metadata,
    Column("PROGRAM_ID", Integer, primary_key=True, autoincrement=False),
    Column("UNIVERSITY", String(100)),
    Column("COUNTRY", String(50)),
    Column("REGION", String(30)),
    Column("FIELD", String(40)),
    Column("PROGRAM_TYPE", String(20)),
    Column("LANGUAGE", String(20)),
    Column("EST_COST_USD", Integer),
    Column("PROVIDER_TYPE", String(30)),
    Column("SCHOLARSHIP", String(1)),
)

interactions = Table(
    "sa_interactions", metadata,
    Column("SESSION_NUM", Integer),
    Column("STUDENT_ID", Integer),
    Column("PROGRAM_ID", Integer),
    Column("DATE", Date),
    Column("ACTION", String(10)),
    Column("SPEND_USD", Float),
    Column("MINUTES_SPENT", Integer),
)

users = Table(
    "app_users", metadata,
    Column("USERNAME", String(50), primary_key=True),
    Column("EMAIL", String(120)),
    Column("PASSWORD_HASH", String(255)),
    Column("CREATED_AT", String(30)),
)

TABLES = {"students": students, "programs": programs, "interactions": interactions}
KEYS = {"students": ["STUDENT_ID"], "programs": ["PROGRAM_ID"], "interactions": []}
COLUMNS = {name: [c.name for c in t.columns] for name, t in TABLES.items()}
DATE_COLS = {"students": ["SIGNUP_DATE"], "interactions": ["DATE"], "programs": []}


def using_azure():
    return bool(os.environ.get("AZURE_SQL_SERVER"))


def _azure_engine(user):
    url = URL.create(
        "mssql+pymssql",
        username=user,
        password=os.environ["AZURE_SQL_PASSWORD"],
        host=os.environ["AZURE_SQL_SERVER"],
        port=1433,
        database=os.environ["AZURE_SQL_DATABASE"],
    )
    return create_engine(url, pool_pre_ping=True, pool_recycle=1800)


@st.cache_resource(show_spinner="Connecting to the database (a paused Azure database can take up to a minute to wake up)...")
def get_engine():
    if not using_azure():
        (ROOT / "data").mkdir(exist_ok=True)
        engine = create_engine(f"sqlite:///{ROOT / 'data' / 'local.db'}")
        metadata.create_all(engine)
        return engine

    user = os.environ["AZURE_SQL_USER"]
    short_server = os.environ["AZURE_SQL_SERVER"].split(".")[0]
    last_error = None
    # free serverless Azure SQL pauses when idle; retry while it wakes up
    for attempt in range(6):
        for u in (user, f"{user}@{short_server}"):
            try:
                engine = _azure_engine(u)
                with engine.connect() as conn:
                    conn.exec_driver_sql("SELECT 1")
                metadata.create_all(engine)
                return engine
            except Exception as e:  # noqa: BLE001
                last_error = e
        time.sleep(10)
    raise RuntimeError(f"Could not connect to Azure SQL: {last_error}")


def table_counts():
    eng = get_engine()
    out = {}
    with eng.connect() as conn:
        for name, t in TABLES.items():
            out[name] = conn.execute(select(func.count()).select_from(t)).scalar() or 0
    return out


def _chunk_size(ncols):
    # SQL Server allows 2100 parameters per statement, SQLite 999 on old versions
    limit = 2000 if using_azure() else 900
    return max(1, limit // ncols)


def clean_upload(name, df):
    """Check and tidy an uploaded CSV. Returns (clean_df, error_message)."""
    df = df.copy()
    df.columns = [str(c).strip().upper() for c in df.columns]
    need = COLUMNS[name]
    missing = [c for c in need if c not in df.columns]
    if missing:
        return None, f"Missing columns: {', '.join(missing)}. Expected: {', '.join(need)}"
    df = df[need]
    for c in DATE_COLS[name]:
        df[c] = pd.to_datetime(df[c], errors="coerce").dt.date
        if df[c].isna().any():
            return None, f"Some values in {c} are not valid dates (use YYYY-MM-DD)."
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()
    return df, None


def load_dataframe(name, df, mode):
    """mode = 'replace' (wipe table first) or 'upsert' (add new rows, update matching IDs)."""
    eng = get_engine()
    table = TABLES[name]
    with eng.begin() as conn:
        if mode == "replace":
            conn.execute(delete(table))
        elif KEYS[name]:
            key = KEYS[name][0]
            ids = df[key].astype(int).tolist()
            for i in range(0, len(ids), 1000):
                conn.execute(delete(table).where(table.c[key].in_(ids[i:i + 1000])))
    df.to_sql(table.name, eng, if_exists="append", index=False, method="multi",
              chunksize=_chunk_size(len(df.columns)))
    load_joined.clear()
    return len(df)


def in_last_seven_days(dates):
    """True for dates in the last 7 days of Aug, Sep, Oct, Nov or Dec (assignment rule)."""
    d = pd.to_datetime(dates)
    month_len = d.apply(lambda x: calendar.monthrange(x.year, x.month)[1])
    return d.dt.month.between(8, 12) & (d.dt.day > month_len - 7)


SORT_ORDER = ["STUDENT_ID", "SESSION_NUM", "DATE", "PROGRAM_ID", "COUNTRY", "FIELD"]


def joined_query(student_id=None):
    i, s, p = interactions, students, programs
    q = (select(
            i.c.STUDENT_ID, i.c.SESSION_NUM, i.c.DATE, i.c.PROGRAM_ID, p.c.COUNTRY, p.c.FIELD,
            p.c.UNIVERSITY, p.c.REGION, p.c.PROGRAM_TYPE, p.c.EST_COST_USD, p.c.PROVIDER_TYPE,
            i.c.ACTION, i.c.SPEND_USD, i.c.MINUTES_SPENT,
            s.c.YEAR_IN_SCHOOL, s.c.MAJOR, s.c.BUDGET_RANGE, s.c.HOME_REGION, s.c.FIRST_GEN, s.c.PREMIUM_MEMBER)
         .select_from(i.join(s, i.c.STUDENT_ID == s.c.STUDENT_ID).join(p, i.c.PROGRAM_ID == p.c.PROGRAM_ID))
         .order_by(i.c.STUDENT_ID, i.c.SESSION_NUM, i.c.DATE, i.c.PROGRAM_ID, p.c.COUNTRY, p.c.FIELD))
    if student_id is not None:
        q = q.where(i.c.STUDENT_ID == int(student_id))
    return q


def _finish(df):
    if df.empty:
        return df
    df["DATE"] = pd.to_datetime(df["DATE"]).dt.date
    df = df[in_last_seven_days(df["DATE"]).values]
    return df.sort_values(SORT_ORDER, kind="stable").reset_index(drop=True)


def household_view(student_id):
    """Students + interactions + programs for one student, sorted as required."""
    with get_engine().connect() as conn:
        df = pd.read_sql(joined_query(student_id), conn)
    return _finish(df)


@st.cache_data(ttl=600, show_spinner="Loading data...")
def load_joined():
    with get_engine().connect() as conn:
        df = pd.read_sql(joined_query(), conn)
    return _finish(df)


def student_profile(student_id):
    with get_engine().connect() as conn:
        df = pd.read_sql(select(students).where(students.c.STUDENT_ID == int(student_id)), conn)
    return df


def ensure_seed_data():
    """Local SQLite only: load the CSVs from data/ the first time, so testing is quick."""
    if using_azure():
        return
    counts = table_counts()
    for name in ["students", "programs", "interactions"]:
        if counts[name] == 0 and (ROOT / "data" / f"{name}.csv").exists():
            df, err = clean_upload(name, pd.read_csv(ROOT / "data" / f"{name}.csv"))
            if not err:
                load_dataframe(name, df, "replace")


def table_exists(name):
    return inspect(get_engine()).has_table(name)
