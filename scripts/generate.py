"""Generate candidate instruction/answer pairs from a local OpenAI-compatible vLLM server."""
import argparse
import concurrent.futures
import json
import random
import time
import urllib.request
from pathlib import Path

from common import read_jsonl, write_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", default="seeds.jsonl")
    p.add_argument("--output", default="data/raw.jsonl")
    p.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    p.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    p.add_argument("--count", type=int, default=3500)
    p.add_argument("--workers", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    seeds = list(read_jsonl(a.seeds))
    rng = random.Random(a.seed)
    output = Path(a.output); output.parent.mkdir(parents=True, exist_ok=True)
    done = list(read_jsonl(output)) if output.exists() else []
    existing = {r["id"] for r in done}
    target = min(a.count, a.limit or a.count)

    def one(i):
        examples = rng_for(i).sample(seeds, min(8, len(seeds)))
        sample = [{"category": x["category"], "instruction": x["instruction"], "context": x["context"], "response": x["response"]} for x in examples]
        prompt = ("Create one NEW diverse, feasible text-only instruction and its correct answer. "
                  "Use the example categories but do not copy their instructions or answers. "
                  "Return only a JSON object with string keys category, instruction, context, response. "
                  "Examples: " + json.dumps(sample, ensure_ascii=False))
        body = json.dumps({"model": a.model, "messages": [{"role": "user", "content": prompt}],
                           "temperature": .8, "max_tokens": 800, "seed": a.seed + i}).encode()
        for attempt in range(4):
            try:
                req = urllib.request.Request(a.url, body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as response:
                    text = json.load(response)["choices"][0]["message"]["content"].strip()
                if text.startswith("```"):
                    text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
                row = json.loads(text)
                if not all(isinstance(row.get(k), str) and row[k].strip() for k in ("category", "instruction", "response")):
                    raise ValueError("incomplete model output")
                return {"id": f"synth-raw-{i:06d}", "category": row["category"], "instruction": row["instruction"],
                        "context": str(row.get("context", "")), "response": row["response"], "source": "synth"}
            except Exception as e:
                if attempt == 3:
                    print(f"request {i} failed: {e}", flush=True)
                    return None
                time.sleep(2 ** attempt)

    def rng_for(i):
        return random.Random(a.seed + i)

    todo = [i for i in range(target) if f"synth-raw-{i:06d}" not in existing]
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool, output.open("a", encoding="utf-8") as f:
        for row in pool.map(one, todo):
            if row:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
    print(f"written={sum(1 for _ in output.open())} target={target}")


if __name__ == "__main__":
    main()
