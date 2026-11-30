"""Parse a Claude data export (conversations.json) into a content-free table.

Usage:
    python src/parse_claude.py data/raw/claude/conversations.json

Output (safe to commit, no message text):
    data/processed/claude_messages.csv  one row per message I sent
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

TZ = "Europe/Istanbul"
ROOT = Path(__file__).resolve().parents[1]


def main(path):
    with open(path, encoding="utf-8") as f:
        conversations = json.load(f)
    rows = []
    for conv in conversations:
        for msg in conv.get("chat_messages", []):
            if msg.get("sender") != "human":
                continue
            rows.append({
                "timestamp": msg["created_at"],
                "tool": "Claude",
                "conversation_id": hashlib.sha256(conv["uuid"].encode()).hexdigest()[:12],
                "length": len(msg.get("text") or ""),
            })
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["timestamp"], format="ISO8601").dt.tz_convert(TZ)
    df = df.sort_values("timestamp").reset_index(drop=True)
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "claude_messages.csv", index=False)
    print(f"Claude: {len(df)} messages, {df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d}")


if __name__ == "__main__":
    main(sys.argv[1])
