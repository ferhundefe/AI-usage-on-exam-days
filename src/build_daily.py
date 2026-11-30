"""Combine every data/processed/*_messages.csv into one daily table with exam features.

Usage:
    python src/build_daily.py

Output:
    data/processed/all_messages.csv
    data/processed/daily_usage.csv
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TZ = "Europe/Istanbul"


def main():
    parts = [pd.read_csv(p) for p in sorted(PROCESSED.glob("*_messages.csv")) if p.name != "all_messages.csv"]
    msgs = pd.concat(parts, ignore_index=True)
    msgs["timestamp"] = pd.to_datetime(msgs["timestamp"], utc=True).dt.tz_convert(TZ)
    msgs = msgs.sort_values("timestamp").reset_index(drop=True)
    msgs.to_csv(PROCESSED / "all_messages.csv", index=False)

    msgs["date"] = msgs["timestamp"].dt.tz_localize(None).dt.normalize()
    msgs["late_night"] = msgs["timestamp"].dt.hour < 5

    exams = pd.read_csv(ROOT / "data" / "exams.csv", parse_dates=["date"])
    exam_days = exams["date"].sort_values().unique()

    days = pd.date_range(msgs["date"].min(), msgs["date"].max(), freq="D")
    daily = (msgs.groupby("date")
                 .agg(messages=("tool", "size"),
                      conversations=("conversation_id", "nunique"),
                      late_night_messages=("late_night", "sum"))
                 .reindex(days, fill_value=0))
    per_tool = msgs.pivot_table(index="date", columns="tool", values="length",
                                aggfunc="size", fill_value=0).reindex(days, fill_value=0)
    per_tool.columns = [f"messages_{c.lower()}" for c in per_tool.columns]
    daily = daily.join(per_tool).rename_axis("date").reset_index()

    def days_to_next(d):
        future = exam_days[exam_days >= d]
        return (future[0] - d).days if len(future) else pd.NA

    def days_since_last(d):
        past = exam_days[exam_days <= d]
        return (d - past[-1]).days if len(past) else pd.NA

    daily["days_to_next_exam"] = daily["date"].map(days_to_next)
    daily["days_since_last_exam"] = daily["date"].map(days_since_last)
    # Exam period = the 7 days before an exam plus the exam day itself.
    daily["exam_period"] = daily["days_to_next_exam"].le(7).fillna(False).astype(bool)
    daily["weekday"] = daily["date"].dt.day_name()
    daily["weekend"] = daily["date"].dt.dayofweek >= 5
    daily.to_csv(PROCESSED / "daily_usage.csv", index=False)
    print(f"{len(msgs)} messages over {len(daily)} days "
          f"({daily['date'].min():%Y-%m-%d} to {daily['date'].max():%Y-%m-%d}), "
          f"{daily['exam_period'].sum()} exam-period days")


if __name__ == "__main__":
    main()
