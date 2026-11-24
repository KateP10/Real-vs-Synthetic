"""Deterministic synthetic filter. Uses ROUGE-L F1 on instructions."""
import argparse
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

from rouge_score import rouge_scorer, tokenize
from common import read_jsonl, write_jsonl


def norm(s):
    return " ".join(s.casefold().split())


class SimilarityIndex:
    def __init__(self, texts, scorer):
        self.texts, self.counts, self.index, self.scorer = [], [], defaultdict(set), scorer
        for text in texts:
            self.add(text)

    def add(self, text):
        i = len(self.texts)
        counts = Counter(tokenize.tokenize(text, None))
        self.texts.append(text); self.counts.append(counts)
        for token in counts:
            self.index[token].add(i)

    def above(self, text, threshold):
        query = Counter(tokenize.tokenize(text, None))
        if not query:
            return False
        candidates = set().union(*(self.index[t] for t in query))
        for i in candidates:
            ref = self.counts[i]
            # ROUGE-L cannot exceed the multiset token overlap.
            shared = sum((query & ref).values())
            if 2 * shared / (sum(query.values()) + sum(ref.values())) < threshold:
                continue
            if self.scorer.score(text, self.texts[i])["rougeL"].fmeasure >= threshold:
                return True
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", required=True)
    p.add_argument("--train-pool", required=True)
    p.add_argument("--val", required=True)
    p.add_argument("--test", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--rejections", default="results/filter_rejections.csv")
    p.add_argument("--target", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    raw = list(read_jsonl(a.raw, a.limit))
    existing = list(read_jsonl(a.train_pool))
    heldout = list(read_jsonl(a.val)) + list(read_jsonl(a.test))
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    seen = {norm(x["instruction"]) for x in existing}
    base = SimilarityIndex([x["instruction"] for x in existing], scorer)
    held = SimilarityIndex([x["instruction"] for x in heldout], scorer)
    rng = random.Random(a.seed)
    rng.shuffle(raw)
    accepted, rejected = [], []
    blacklist = ("image", "picture", "draw", "graph", "video", "audio file")
    for row in raw:
        instr = row["instruction"].strip()
        response = row["response"].strip()
        reason = None
        if not 10 <= len(instr) <= 2000 or not 2 <= len(response) <= 12000:
            reason = "length"
        elif any(word in instr.casefold() for word in blacklist):
            reason = "blacklist"
        elif norm(instr) in seen:
            reason = "duplicate"
        elif held.above(instr, .6):
            reason = "heldout_rouge"
        elif base.above(instr, .7):
            reason = "train_rouge"
        if reason:
            rejected.append((row["id"], reason))
        else:
            row["source"] = "synth"
            accepted.append(row)
            seen.add(norm(instr))
            base.add(instr)
    if len(accepted) < min(a.target, a.limit or a.target):
        raise SystemExit(f"Only {len(accepted)} accepted; need {min(a.target, a.limit or a.target)}")
    write_jsonl(a.output, accepted[:min(a.target, a.limit or a.target)])
    Path(a.rejections).parent.mkdir(parents=True, exist_ok=True)
    with open(a.rejections, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "reason"]); w.writerows(rejected)
    print(f"accepted={len(accepted)} written={min(a.target, a.limit or a.target)} rejected={len(rejected)}")


if __name__ == "__main__":
    main()
