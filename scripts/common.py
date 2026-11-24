import json
from pathlib import Path

SYSTEM = "Answer the user's instruction accurately and concisely."
FIELDS = {"id", "category", "instruction", "context", "response", "source"}


def read_jsonl(path, limit=None):
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f):
            if limit is not None and n >= limit:
                break
            row = json.loads(line)
            if not FIELDS <= row.keys():
                raise ValueError(f"{path}:{n + 1}: missing fields {FIELDS - row.keys()}")
            yield row


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def user_text(row):
    text = row["instruction"].strip()
    context = row.get("context", "").strip()
    return text + ("\n\nContext:\n" + context if context else "")


def prompt_messages(row):
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user_text(row)}]
