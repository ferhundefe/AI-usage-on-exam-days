"""Parse a ChatGPT data export into a content-free table.

Usage:
    python src/parse_chatgpt.py data/raw/chatgpt
    (folder holding conversations.json or conversations-000.json, conversations-001.json, ...)

Output (safe to commit, no message text):
    data/processed/chatgpt_messages.csv  one row per message I sent
"""
import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

TZ = "Europe/Istanbul"
ROOT = Path(__file__).resolve().parents[1]


def text_length(content):
    parts = content.get("parts") or []
    return sum(len(p) for p in parts if isinstance(p, str))


def main(folder):
    files = sorted(Path(folder).glob("conversations*.json"))
    rows = []
    for f in files:
        with open(f, encoding="utf-8") as fh:
            conversations = json.load(fh)
        for conv in conversations:
            conv_id = hashlib.sha256(str(conv.get("conversation_id") or conv.get("id")).encode()).hexdigest()[:12]
            for node in (conv.get("mapping") or {}).values():
                msg = node.get("message")
                if not msg or msg.get("author", {}).get("role") != "user" or not msg.get("create_time"):
                    continue
                if (msg.get("metadata") or {}).get("is_visually_hidden_from_conversation"):
                    continue  # system-injected context, not something I typed
                rows.append({
                    "timestamp": pd.to_datetime(msg["create_time"], unit="s", utc=True),
                    "tool": "ChatGPT",
                    "conversation_id": conv_id,
                    "length": text_length(msg.get("content") or {}),
                })
    df = pd.DataFrame(rows)
    df["timestamp"] = df["timestamp"].dt.tz_convert(TZ)
    df = df.sort_values("timestamp").reset_index(drop=True)
    out = ROOT / "data" / "processed"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "chatgpt_messages.csv", index=False)
    print(f"ChatGPT: {len(df)} messages in {len(files)} file(s), "
          f"{df['timestamp'].min():%Y-%m-%d} to {df['timestamp'].max():%Y-%m-%d}")


if __name__ == "__main__":
    main(sys.argv[1])
