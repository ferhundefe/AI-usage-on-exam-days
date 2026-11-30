"""Figures for the EDA: weekly timeline by tool, and the exam event-study plot."""
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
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
