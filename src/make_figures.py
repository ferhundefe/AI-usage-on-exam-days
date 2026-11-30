"""Figures for the EDA: weekly timeline by tool, and the exam event-study plot."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures"; OUT.mkdir(exist_ok=True)
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"Gemini": "#257de0", "Claude": "#f47230", "ChatGPT": "#00b894"}
START = pd.Timestamp("2026-02-01")

daily = pd.read_csv(ROOT / "data/processed/daily_usage.csv", parse_dates=["date"])
exams = pd.read_csv(ROOT / "data/exams.csv", parse_dates=["date"])
daily = daily[daily.date >= START]


def style(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, lw=0.8); ax.set_axisbelow(True)


def titles(fig, title, subtitle):
    fig.text(0.012, 0.975, title, fontsize=12, color=INK, va="top")
    fig.text(0.012, 0.905, subtitle, fontsize=9, color=MUTED, va="top")


# 1) Weekly messages, stacked by tool, with exam days marked
weekly = daily.set_index("date")[["messages_gemini", "messages_claude", "messages_chatgpt"]].resample("W-MON", label="left").sum()
fig, ax = plt.subplots(figsize=(10, 4.4), dpi=200)
bottom = 0
for col, tool in (("messages_gemini", "Gemini"), ("messages_claude", "Claude"), ("messages_chatgpt", "ChatGPT")):
    ax.bar(weekly.index, weekly[col], bottom=bottom, width=5.6, align="edge",
           color=COLORS[tool], label=tool, edgecolor="white", linewidth=1)
    bottom = bottom + weekly[col]
ymax = bottom.max() * 1.08
ax.set_ylim(0, ymax)
for day in exams.date.unique():
    ax.plot([day, day], [0, ymax], color=INK, lw=0.8, ls=(0, (2, 2)), zorder=0, alpha=0.6)
ax.xaxis.set_major_locator(mdates.MonthLocator())
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
style(ax)
fig.legend(frameon=False, loc="upper right", bbox_to_anchor=(0.99, 0.99), ncol=3, fontsize=9, labelcolor=INK)
titles(fig, "Messages I sent to AI assistants per week, 2026",
       "Dashed lines: exam days (Spring midterms & finals, Fall midterms)")
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(OUT / "weekly_usage_by_tool.png"); plt.close(fig)

# 2) Event study: average messages per day relative to each exam date
rows = []
series = daily.set_index("date")["messages"]
for day in exams.date.unique():
    for k in range(-14, 4):
        t = day + pd.Timedelta(days=k)
        if t in series.index:
            rows.append((k, series[t]))
ev = pd.DataFrame(rows, columns=["rel_day", "messages"]).groupby("rel_day").messages.mean()
base = daily[~daily.exam_period].messages.mean()
fig, ax = plt.subplots(figsize=(10, 4.2), dpi=200)
ax.plot(ev.index, ev.values, color=COLORS["Gemini"], lw=2, marker="o", ms=5)
ax.axhline(base, color=MUTED, lw=1, ls=(0, (3, 3)))
ax.text(-14, base, f"  average on non-exam days ({base:.1f})", va="bottom", fontsize=9, color=MUTED)
ax.axvline(0, color=INK, lw=0.8, alpha=0.5)
ax.text(0.15, ax.get_ylim()[1] * 0.95, "exam day", fontsize=9, color=MUTED, va="top")
ax.set_xticks(range(-14, 4, 2))
ax.set_xlabel("Days relative to exam", fontsize=9, color=MUTED)
ax.set_ylim(bottom=0)
style(ax)
titles(fig, "Average messages per day around an exam",
       f"ChatGPT + Claude + Gemini, averaged over {exams.date.nunique()} exam dates in 2026")
fig.tight_layout(rect=(0, 0, 1, 0.86))
fig.savefig(OUT / "event_study.png"); plt.close(fig)

# 3) Hour-of-day heatmap: share of messages in each hour, exam period vs other days
msgs = pd.read_csv(ROOT / "data/processed/all_messages.csv")
msgs["ts"] = pd.to_datetime(msgs.timestamp, utc=True).dt.tz_convert("Europe/Istanbul")
msgs["date"] = msgs.ts.dt.tz_localize(None).dt.normalize()
msgs = msgs.merge(daily[["date", "exam_period"]], on="date")
msgs["hour"] = msgs.ts.dt.hour
share = (pd.crosstab(msgs.exam_period, msgs.hour, normalize="index")
           .reindex(columns=range(24), fill_value=0).reindex([True, False]) * 100)
counts = msgs.exam_period.value_counts()

fig, ax = plt.subplots(figsize=(10, 2.9), dpi=200)
im = ax.imshow(share.values, aspect="auto", cmap="Blues", vmin=0)
ax.set_yticks([0, 1], [f"Exam period (n={counts[True]})", f"Other days (n={counts[False]})"])
ax.set_xticks(range(0, 24, 2), [f"{h:02d}:00" for h in range(0, 24, 2)])
ax.set_xticks([x - 0.5 for x in range(1, 24)], minor=True)
ax.set_yticks([0.5], minor=True)
ax.grid(which="minor", color="white", linewidth=2)
ax.tick_params(which="both", length=0, colors=MUTED, labelsize=9)
for s in ax.spines.values():
    s.set_visible(False)
for (r, c), v in np.ndenumerate(share.values):
    if v >= 8:
        ax.text(c, r, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white")
cb = fig.colorbar(im, ax=ax, pad=0.01, fraction=0.03)
cb.set_label("% of messages", fontsize=8, color=MUTED); cb.ax.tick_params(labelsize=8, colors=MUTED)
cb.outline.set_visible(False)
titles(fig, "When during the day I message AI assistants",
       "Share of messages per hour (Feb–Nov 2026); each row sums to 100%. Numbers shown for cells ≥ 8%")
fig.tight_layout(rect=(0, 0, 1, 0.80))
fig.savefig(OUT / "hour_of_day_heatmap.png"); plt.close(fig)
