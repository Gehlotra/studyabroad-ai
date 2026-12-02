"""
Generates the three StudyAbroad AI datasets (synthetic, for the class project).

Structure mirrors the retail case study:
  students.csv      is like 400_households.csv
  programs.csv      is like 400_products.csv
  interactions.csv  is like 400_transactions.csv

Interactions only fall in the last 7 days of Aug, Sep, Oct, Nov and Dec 2025,
matching the assignment's date rule.

Run:  python analysis/generate_data.py
"""
import random
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 11  # Group 11
rng = np.random.default_rng(SEED)
random.seed(SEED)

OUT = Path(__file__).resolve().parent.parent / "data"
OUT.mkdir(exist_ok=True)

YEAR = 2025
# last 7 days of each month
WINDOWS = {
    "Aug": (date(YEAR, 8, 25), date(YEAR, 8, 31)),
    "Sep": (date(YEAR, 9, 24), date(YEAR, 9, 30)),
    "Oct": (date(YEAR, 10, 25), date(YEAR, 10, 31)),
    "Nov": (date(YEAR, 11, 24), date(YEAR, 11, 30)),
    "Dec": (date(YEAR, 12, 25), date(YEAR, 12, 31)),
}
SEASON = {"Aug": 0.8, "Sep": 1.0, "Oct": 1.25, "Nov": 1.2, "Dec": 0.7}

FIELDS = ["Business", "Engineering", "Computer Science", "Health Sciences",
          "Arts & Design", "Languages", "Environmental Science", "Social Sciences"]

# country: (region, language, cost level in USD for one semester, cluster)
COUNTRIES = {
    "United Kingdom": ("Europe", "English", 16000, "UK-Ireland"),
    "Ireland": ("Europe", "English", 14500, "UK-Ireland"),
    "Spain": ("Europe", "Spanish", 11000, "Spanish"),
    "Mexico": ("Latin America", "Spanish", 8000, "Spanish"),
    "France": ("Europe", "French", 13500, "Western Europe"),
    "Italy": ("Europe", "Italian", 12500, "Western Europe"),
    "Germany": ("Europe", "German", 11500, "Western Europe"),
    "Netherlands": ("Europe", "Dutch", 13000, "Western Europe"),
    "Denmark": ("Europe", "Danish", 15000, "Nordic"),
    "Sweden": ("Europe", "Swedish", 14000, "Nordic"),
    "Japan": ("Asia", "Japanese", 13000, "East Asia"),
    "South Korea": ("Asia", "Korean", 10500, "East Asia"),
    "Singapore": ("Asia", "English", 14000, "East Asia"),
    "Australia": ("Oceania", "English", 17000, "Oceania"),
    "New Zealand": ("Oceania", "English", 15000, "Oceania"),
    "Canada": ("North America", "English", 12000, "Other"),
    "Brazil": ("Latin America", "Portuguese", 8500, "Other"),
    "South Africa": ("Africa", "English", 9000, "Other"),
    "India": ("Asia", "English", 7000, "Other"),
    "Czech Republic": ("Europe", "Czech", 9500, "Western Europe"),
    "Thailand": ("Asia", "Thai", 7500, "Other"),
}

UNIVERSITIES = {
    "United Kingdom": ["University of Edinburgh", "King's College London", "Newcastle University", "University of Manchester"],
    "Ireland": ["Trinity College Dublin", "University College Dublin"],
    "Spain": ["Universitat de Barcelona", "Universidad Carlos III de Madrid", "Universidad de Salamanca"],
    "Mexico": ["Tecnologico de Monterrey", "UNAM"],
    "France": ["Sciences Po", "Universite Paris-Saclay"],
    "Italy": ["Universita di Bologna", "Sapienza Universita di Roma"],
    "Germany": ["Technical University of Munich", "Humboldt University of Berlin"],
    "Netherlands": ["University of Amsterdam", "Maastricht University"],
    "Denmark": ["University of Copenhagen", "Technical University of Denmark"],
    "Sweden": ["Lund University", "KTH Royal Institute of Technology"],
    "Japan": ["University of Tokyo", "Waseda University"],
    "South Korea": ["Yonsei University", "Korea University"],
    "Singapore": ["National University of Singapore", "Nanyang Technological University"],
    "Australia": ["University of Melbourne", "UNSW Sydney"],
    "New Zealand": ["University of Auckland", "University of Otago"],
    "Canada": ["McGill University", "University of British Columbia"],
    "Brazil": ["Universidade de Sao Paulo"],
    "South Africa": ["University of Cape Town"],
    "India": ["Ashoka University", "University of Delhi"],
    "Czech Republic": ["Charles University"],
    "Thailand": ["Chulalongkorn University"],
}

# which clusters each major leans toward
MAJOR_CLUSTERS = {
    "Business": ["UK-Ireland", "East Asia", "Western Europe"],
    "Engineering": ["Western Europe", "Nordic", "East Asia"],
    "Computer Science": ["East Asia", "Nordic", "UK-Ireland"],
    "Health Sciences": ["UK-Ireland", "Oceania", "Other"],
    "Arts & Design": ["Western Europe", "UK-Ireland", "Spanish"],
    "Languages": ["Spanish", "Western Europe", "East Asia"],
    "Environmental Science": ["Oceania", "Nordic", "Other"],
    "Social Sciences": ["Spanish", "Western Europe", "Other"],
}

TYPE_MULT = {"Summer": 0.45, "Semester": 1.0, "Year": 1.8}


def make_programs():
    rows, pid = [], 1001
    for country, unis in UNIVERSITIES.items():
        region, lang, base, _ = COUNTRIES[country]
        for uni in unis:
            n = int(rng.integers(5, 9))
            fields = rng.choice(FIELDS, size=n, replace=True)
            for f in fields:
                ptype = rng.choice(["Semester", "Summer", "Year"], p=[0.55, 0.3, 0.15])
                provider = rng.choice(["Direct exchange", "Third-party"], p=[0.6, 0.4])
                cost = base * TYPE_MULT[ptype] * (1.25 if provider == "Third-party" else 1.0)
                cost *= rng.normal(1.0, 0.08)
                language = lang if (f == "Languages" and lang != "English") else "English"
                rows.append({
                    "PROGRAM_ID": pid,
                    "UNIVERSITY": uni,
                    "COUNTRY": country,
                    "REGION": region,
                    "FIELD": f,
                    "PROGRAM_TYPE": ptype,
                    "LANGUAGE": language,
                    "EST_COST_USD": int(round(cost, -1)),
                    "PROVIDER_TYPE": provider,
                    "SCHOLARSHIP": "Y" if rng.random() < 0.35 else "N",
                })
                pid += 1
    return pd.DataFrame(rows)


def make_students(n=400):
    years = ["Freshman", "Sophomore", "Junior", "Senior", "Graduate"]
    age_for_year = {"Freshman": "18-20", "Sophomore": "18-20", "Junior": "21-23",
                    "Senior": "21-23", "Graduate": "24-26"}
    rows = []
    for sid in range(1, n + 1):
        year = rng.choice(years, p=[0.12, 0.27, 0.31, 0.2, 0.1])
        age = age_for_year[year]
        if year == "Graduate" and rng.random() < 0.35:
            age = "27+"
        signup = date(YEAR, 1, 5) + timedelta(days=int(rng.integers(0, 225)))
        rows.append({
            "STUDENT_ID": sid,
            "AGE_RANGE": age,
            "YEAR_IN_SCHOOL": year,
            "MAJOR": rng.choice(FIELDS),
            "GPA_RANGE": rng.choice(["2.5-2.9", "3.0-3.4", "3.5-4.0"], p=[0.2, 0.42, 0.38]),
            "BUDGET_RANGE": rng.choice(["Under $5k", "$5k-10k", "$10k-20k", "$20k+"], p=[0.2, 0.35, 0.33, 0.12]),
            "HOME_REGION": rng.choice(["Midwest", "Northeast", "South", "West"], p=[0.4, 0.2, 0.22, 0.18]),
            "FIRST_GEN": "Y" if rng.random() < 0.3 else "N",
            "PREMIUM_MEMBER": "Y" if rng.random() < 0.25 else "N",
            "SIGNUP_DATE": signup.isoformat(),
        })
    return pd.DataFrame(rows)


BUDGET_MAX = {"Under $5k": 7000, "$5k-10k": 12000, "$10k-20k": 22000, "$20k+": 60000}


def make_interactions(students, programs):
    prog_by_cluster = {}
    programs = programs.copy()
    programs["CLUSTER"] = programs["COUNTRY"].map(lambda c: COUNTRIES[c][3])
    for cl, g in programs.groupby("CLUSTER"):
        prog_by_cluster[cl] = g
    win_names = list(WINDOWS)
    sessions = []  # (date, student_id, [rows])

    for s in students.itertuples(index=False):
        engage = rng.lognormal(mean=0.0, sigma=0.5)
        # how serious this student is about actually applying (stays the same all year)
        intent = rng.beta(2, 5)
        if s.PREMIUM_MEMBER == "Y":
            engage *= 1.6
            intent *= 1.4
        if s.YEAR_IN_SCHOOL in ("Sophomore", "Junior"):
            intent *= 1.25
        pattern = rng.random()
        if s.STUDENT_ID == 10:
            active = win_names  # make sure the demo student has data everywhere
            engage = max(engage, 1.2)
        elif pattern < 0.22:      # disengaging students: stop after Aug-Oct
            active = win_names[: int(rng.integers(1, 4))]
        elif pattern < 0.32:      # late joiners
            active = win_names[2:]
        else:
            active = win_names
        prefs = MAJOR_CLUSTERS[s.MAJOR]
        max_cost = BUDGET_MAX[s.BUDGET_RANGE] * (0.9 if s.FIRST_GEN == "Y" else 1.0)

        for w in win_names:
            if w not in active:
                continue
            lam = 1.3 * engage * SEASON[w]
            # disengaging students fade out in their last active window
            if pattern < 0.22 and w == active[-1] and s.STUDENT_ID != 10:
                lam *= 0.6
            n_sess = rng.poisson(lam)
            if s.STUDENT_ID == 10:
                n_sess = max(n_sess, 1)
            start, end = WINDOWS[w]
            for _ in range(n_sess):
                d = start + timedelta(days=int(rng.integers(0, (end - start).days + 1)))
                focus = rng.choice(prefs, p=[0.55, 0.3, 0.15])
                pool = prog_by_cluster[focus]
                k = int(rng.integers(2, 8))
                rows = []
                chosen = set()
                for _ in range(k):
                    src = pool if rng.random() < 0.8 else programs
                    cand = src[src["FIELD"] == s.MAJOR] if rng.random() < 0.6 else src
                    if len(cand) == 0:
                        cand = src
                    affordable = cand[cand["EST_COST_USD"] <= max_cost]
                    if len(affordable) > 0 and rng.random() < 0.75:
                        cand = affordable
                    p = cand.sample(1, random_state=int(rng.integers(0, 1e9))).iloc[0]
                    if p.PROGRAM_ID in chosen:
                        continue
                    chosen.add(p.PROGRAM_ID)
                    rows.append((p, "View", 0.0, int(rng.integers(1, 9))))
                    if rng.random() < 0.15 + 0.4 * intent:
                        rows.append((p, "Save", 0.0, int(rng.integers(1, 4))))
                        apply_p = min(0.7, 0.6 * intent)
                        if w in ("Oct", "Nov"):
                            apply_p *= 1.4
                        if rng.random() < apply_p:
                            fee = 35.0 if p.PROVIDER_TYPE == "Direct exchange" else 60.0
                            rows.append((p, "Apply", fee, int(rng.integers(10, 31))))
                            if rng.random() < 0.3:
                                rows.append((p, "Deposit", float(rng.choice([150, 200, 250, 300])), int(rng.integers(3, 9))))
                if rows:
                    sessions.append((d, s.STUDENT_ID, rows))

    sessions.sort(key=lambda x: (x[0], x[1]))
    out, snum = [], 50001
    for d, sid, rows in sessions:
        for p, action, spend, minutes in rows:
            out.append({
                "SESSION_NUM": snum,
                "STUDENT_ID": sid,
                "PROGRAM_ID": int(p.PROGRAM_ID),
                "DATE": d.isoformat(),
                "ACTION": action,
                "SPEND_USD": spend,
                "MINUTES_SPENT": minutes,
            })
        snum += 1
    return pd.DataFrame(out)


if __name__ == "__main__":
    programs = make_programs()
    students = make_students()
    interactions = make_interactions(students, programs)
    programs.to_csv(OUT / "programs.csv", index=False)
    students.to_csv(OUT / "students.csv", index=False)
    interactions.to_csv(OUT / "interactions.csv", index=False)
    print(f"programs: {len(programs)}  students: {len(students)}  interactions: {len(interactions)}")
