# Exam Season and My AI Use

**DSA 210 – Introduction to Data Science · Course Project**

## Motivation

As a student, I regularly use three AI assistants: ChatGPT, Claude and Gemini. I have the impression that my use of these tools changes a lot around exams. I may use them more often and at later hours. This project uses my own complete AI conversation history to test whether exam periods really change how much and when I use AI.

## Research Questions & Hypotheses

- **H1 – Volume:** I send more messages to AI assistants in the days before an exam than on other days.
  - **H0:** Daily message volume does not differ between pre-exam days and other days.
- **H2 – Timing:** During exam periods, a larger share of my AI use happens late at night (00:00–05:00).

## Data

All data belongs to me and covers my full history on each platform.

| Source | What it gives | How it is obtained |
|---|---|---|
| ChatGPT | All conversations with timestamps per message | Settings → Data controls → Export data (`conversations-*.json`) |
| Claude | All conversations with timestamps per message | Settings → Privacy → Export data (`conversations.json`) |
| Gemini | Prompt history with timestamps | Google Takeout → My Activity → Gemini Apps (JSON) |
| Exam calendar | Dates of my midterms and finals for each course | My course schedules and the university academic calendar → `exams.csv` |

**Privacy:** Conversation contents are never committed. Raw exports stay in `data/raw/` (excluded with `.gitignore`). Only aggregated tables are published, such as daily message counts per tool, and hour-of-day distributions.

## Methodology

1. **Data processing:** Parse the ChatGPT, Claude and Gemini exports into one unified table (`timestamp, tool, conversation_id, length`; conversation IDs are hashed). Keep only my own messages, then aggregate into a daily table with features such as days to next exam, exam period flag, weekday/weekend, semester/holiday.
2. **Exploratory analysis:**
   - Daily usage timeline with exam dates marked
   - Event-study plot: average daily messages from 14 days before to 3 days after each exam
   - Hour-of-day heatmaps for exam vs. non-exam periods
   - Tool share over time
3. **Statistical tests:**
   - Mann–Whitney U and permutation tests for daily volume (H1)
   - Chi-square test for the late-night share (H2)
   - Robustness check: exam vs. other days within weekdays and weekends separately, and a stratified permutation test that compares days only within the same month and day type
4. **Prediction model:** A simple classifier (logistic regression and a decision tree) predicts whether a day falls in an exam period from that day's usage features (message count, late-night messages, average message length, tool used). It is evaluated on held-out days, and I check which features matter most.

## Preliminary Results

Data: 1,408 messages in total (657 Gemini prompts, 492 ChatGPT messages, 259 Claude messages). Most ChatGPT messages are from 2023–2024, before the exam calendar starts. The analysis window is February–November 2026, which covers 17 exams on 14 distinct dates and 984 messages.

![Weekly usage by tool](figures/weekly_usage_by_tool.png)

![Event study around exams](figures/event_study.png)

- **H1 – supported.** In exam periods (the 7 days before an exam plus the exam day) I sent **8.5 messages/day**, compared with **1.8/day** on other days (4.7×). Using semester days only, the comparison is 2.7/day (3.2×). Both a Mann–Whitney U test and a permutation test give p < 0.001. Usage starts rising about 8 days before an exam, peaks the day before, and falls back within 2–3 days.
- **H1 holds after controls.** The effect holds for weekdays (9.0 vs 3.0 messages/day, p < 0.001) and weekends (7.0 vs 1.9, p = 0.001). Comparing days only within the same month and day type, exam-period days still have **5.1 more messages/day** (stratified permutation p < 0.001). So the increase is not explained by weekends or by busy months.
- **H2 – supported (weaker).** 12.0% of exam-period messages were sent between 00:00 and 04:59, compared with 7.3% on other days (chi-square p = 0.019). The heatmap shows where this comes from: in exam periods 7.9% of messages fall in the 00:00 hour (vs 4.0% on other days), while early-morning use (08:00–09:59) almost disappears (0.7% vs 5.7%).

![Hour-of-day heatmap](figures/hour_of_day_heatmap.png)
- **Note:** Some non-exam weeks are also busy, for example mid-March. This project focuses only on exam periods, so other coursework is treated as part of normal days. That makes the exam effect, if anything, a conservative estimate.

## How to Run

```bash
pip install -r requirements.txt
python src/parse_chatgpt.py data/raw/chatgpt
python src/parse_claude.py data/raw/claude/conversations.json
python src/parse_gemini.py "data/raw/gemini/Etkinliğim.json"
python src/build_daily.py      # merges tools, adds exam features
python src/run_tests.py        # H1, H2 and robustness tests
python src/make_figures.py     # weekly chart, event study, hour-of-day heatmap
```

## Possible Confounders

- **Platform adoption:** I switched tools over time (ChatGPT → Gemini → Claude). All three tools are combined, so a switch alone does not change total volume, and the same-month comparison in the robustness test removes slow changes in usage over the year.
- **Weekends and busy months:** Checked directly with the robustness tests above.
- **Semester breaks:** Usage naturally drops during holidays, so comparisons are made within semesters.

## Repository Structure

```
├── data/
│   ├── raw/          # original exports, not committed
│   └── processed/    # aggregated, content-free tables
│   └── exams.csv     # my exam calendar
├── figures/          # charts used in this README
├── src/              # parsers, daily table, tests, figures
├── requirements.txt
└── README.md
```

## Timeline & Status

| Stage | Content | Status |
|---|---|---|
| Proposal | Research questions, data sources, plan | ✅ Done |
| Data collection & EDA | Export and merge ChatGPT, Claude and Gemini, build exam calendar, exploratory visualizations | ✅ Done |
| Hypothesis testing | Mann–Whitney U, permutation and chi-square tests for H1 and H2; robustness check for weekends and month | ✅ Done |
| Prediction model & final report | Simple exam-period classifier, findings and limitations | ⏳ Planned |
