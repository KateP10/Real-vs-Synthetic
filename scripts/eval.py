import argparse
import csv
import json
from pathlib import Path
from rouge_score import rouge_scorer
from sacrebleu.metrics import CHRF
from common import read_jsonl


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", default="data/test.jsonl")
    p.add_argument("--preds", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    refs = {r["id"]: r for r in read_jsonl(a.test, a.limit)}
    preds = [json.loads(x) for x in open(a.preds, encoding="utf-8") if x.strip()]
    if a.limit: preds = preds[:a.limit]
    if len(preds) != len(refs) or {x["id"] for x in preds} != set(refs):
        raise SystemExit("Prediction IDs/count do not exactly match test")
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    chrf = CHRF()
    out = Path(a.output); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "category", "rougeL_f1", "chrf", "exact_match"])
        scores, chrf_scores = [], []
        for x in preds:
            ref = refs[x["id"]]
            pred = x["prediction"].strip()
            score = scorer.score(ref["response"], pred)["rougeL"].fmeasure
            chrf_score = chrf.sentence_score(pred, [ref["response"]]).score
            scores.append(score)
            chrf_scores.append(chrf_score)
            w.writerow([x["id"], ref["category"], score, chrf_score, int(pred.casefold() == ref["response"].strip().casefold())])
    print(json.dumps({"count": len(scores), "mean_rougeL_f1": sum(scores)/len(scores), "mean_chrf": sum(chrf_scores)/len(chrf_scores)}))


if __name__ == "__main__":
    main()
