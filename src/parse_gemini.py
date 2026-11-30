"""Parse a Google Takeout 'My Activity > Gemini Apps' export into a content-free table.

Usage:
    python src/parse_gemini.py "data/raw/gemini/Etkinliğim.json"

Output (safe to commit, no prompt text):
    data/processed/gemini_messages.csv  one row per prompt I sent
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

TZ = "Europe/Istanbul"
ROOT = Path(__file__).resolve().parents[1]
# Takeout titles look like "<prompt> sorgusuna yanıt istendi" (TR) or "Prompted <prompt>" (EN).
SUFFIX_TR = " sorgusuna yanıt istendi"
PREFIX_EN = "Prompted "


def prompt_length(title):
    if title.endswith(SUFFIX_TR):
        return len(title[: -len(SUFFIX_TR)])
    if title.startswith(PREFIX_EN):
        return len(title[len(PREFIX_EN):])
    return None  # Canvas creation, feedback, etc. are not prompts


def main(path):
    with open(path, encoding="utf-8") as f:
        activity = json.load(f)
    rows = []
    for item in activity:
        length = prompt_length(item.get("title", ""))
        if length is None or "time" not in item:
            continue
        urls = [d.get("url", "") for d in item.get("details", []) if "gemini.google.com/app/" in d.get("url", "")]
        rows.append({
            "timestamp": item["time"],
            "tool": "Gemini",
            # Hash the chat id so no link to the original conversation is published.
            "conversation_id": hashlib.sha256(urls[0].rsplit("/", 1)[-1].encode()).hexdigest()[:12] if urls else None,
            "length": length,
        })
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601").dt.tz_convert(TZ)
    df = df.sort_values("timestamp").reset_index(drop=True)
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "gemini_messages.csv", index=False)
    print(f"Gemini: {len(df)} prompts, {df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d}")


if __name__ == "__main__":
    main(sys.argv[1])
