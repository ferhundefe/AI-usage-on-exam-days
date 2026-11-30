"""Hypothesis tests H1 (volume) and H2 (late-night share): exam period vs other days.

Exam period = the 7 days before an exam plus the exam day. Analysis window starts
2026-02-01 (before that there is almost no usage). The 'semester only' version drops
the summer break (2026-06-10 to 2026-09-14).
"""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
daily = pd.read_csv(P / "daily_usage.csv", parse_dates=["date"])
daily = daily[daily.date >= "2026-02-01"]
semester = daily[~daily.date.between("2026-06-10", "2026-09-14")]


def permutation_p(values, labels, n=10_000, seed=0):
    rng = np.random.default_rng(seed)
    obs = values[labels].mean() - values[~labels].mean()
    perm = np.array([values[p].mean() - values[~p].mean()
                     for p in (rng.permutation(labels) for _ in range(n))])
    return (perm >= obs).mean()


print("H1 - daily message volume, exam period vs other days")
for name, d in (("All days Feb-Nov 2026", daily), ("Semester days only", semester)):
    a, b = d[d.exam_period].messages, d[~d.exam_period].messages
    mw = stats.mannwhitneyu(a, b, alternative="greater")
    p_perm = permutation_p(d.messages.to_numpy(), d.exam_period.to_numpy())
    print(f"  {name}: exam {a.mean():.1f}/day (n={len(a)}) vs other {b.mean():.1f}/day (n={len(b)}), "
          f"x{a.mean() / b.mean():.1f}; Mann-Whitney p={mw.pvalue:.2g}; permutation p={p_perm:.4f}")

print("\nH2 - share of messages sent 00:00-04:59")
m = pd.read_csv(P / "all_messages.csv")
m["ts"] = pd.to_datetime(m.timestamp, utc=True).dt.tz_convert("Europe/Istanbul")
m["date"] = m.ts.dt.tz_localize(None).dt.normalize()
m = m.merge(daily[["date", "exam_period"]], on="date")
m["late_night"] = m.ts.dt.hour < 5
table = pd.crosstab(m.exam_period, m.late_night)
chi2, p, *_ = stats.chi2_contingency(table)
share = m.groupby("exam_period").late_night.mean()
print(f"  exam period {share[True]:.1%} vs other {share[False]:.1%}; chi-square p={p:.3f}")


print("\nH1 robustness - controlling for weekends and month (semester days only)")
s = semester.copy()
s["day_type"] = np.where(s.weekend, "weekend", "weekday")
for t, g in s.groupby("day_type"):
    a, b = g[g.exam_period].messages, g[~g.exam_period].messages
    print(f"  {t}s: exam {a.mean():.1f}/day (n={len(a)}) vs other {b.mean():.1f}/day (n={len(b)}), "
          f"Mann-Whitney p={stats.mannwhitneyu(a, b, alternative='greater').pvalue:.2g}")

# Stratified permutation: shuffle the exam label only within month x weekday/weekend strata,
# so the null keeps each month's and each day type's usage level.
s["stratum"] = s.date.dt.month.astype(str) + "_" + s.day_type
values, labels = s.messages.to_numpy(), s.exam_period.to_numpy()
groups = [np.flatnonzero(s.stratum.to_numpy() == k) for k in s.stratum.unique()]


def within_stratum_diff(lab):
    diffs, weights = [], []
    for idx in groups:
        l, v = lab[idx], values[idx]
        if l.any() and (~l).any():
            diffs.append(v[l].mean() - v[~l].mean()); weights.append(l.sum())
    return np.average(diffs, weights=weights)


rng = np.random.default_rng(0)
obs = within_stratum_diff(labels)
perm = []
for _ in range(10_000):
    lab = labels.copy()
    for idx in groups:
        lab[idx] = rng.permutation(lab[idx])
    perm.append(within_stratum_diff(lab))
p_strat = (np.array(perm) >= obs).mean()
print(f"  Same month & same day type: exam days have {obs:.1f} more messages/day on average; "
      f"stratified permutation p={p_strat:.4f}")
