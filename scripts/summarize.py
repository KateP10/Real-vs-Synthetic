"""Summarize saved per-example metrics and validation losses."""
import csv
import statistics
from pathlib import Path


def mean(path, column):
    with path.open(newline="", encoding="utf-8") as f:
        values = [float(row[column]) for row in csv.DictReader(f)]
    if len(values) != 2000:
        raise ValueError(f"{path}: expected 2000 rows, got {len(values)}")
    return statistics.mean(values)


def val_loss(path):
    with path.open(newline="", encoding="utf-8") as f:
        values = [float(row["val_loss"]) for row in csv.DictReader(f) if row["val_loss"]]
    if not values:
        raise ValueError(f"No validation loss in {path}")
    return min(values)


def main():
    rows = []
    for condition in ("base", "real", "synth"):
        seeds = (None,) if condition == "base" else (42, 43, 44)
        for seed in seeds:
            name = condition if seed is None else f"{condition}_seed{seed}"
            path = Path("results") / f"{name}_per_example.csv"
            rows.append({"condition": condition, "seed": "" if seed is None else seed,
                         "rougeL_f1": mean(path, "rougeL_f1"),
                         "chrf": mean(path, "chrf"),
                         "exact_match": mean(path, "exact_match"),
                         "val_loss": "" if seed is None else val_loss(Path("logs") / f"{name}.csv")})
    out = Path("results/metrics.csv")
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
    print(out)
    for condition in ("real", "synth"):
        group = [r for r in rows if r["condition"] == condition]
        print(condition, "ROUGE-L", statistics.mean(r["rougeL_f1"] for r in group),
              "±", statistics.stdev(r["rougeL_f1"] for r in group),
              "chrF", statistics.mean(r["chrf"] for r in group),
              "±", statistics.stdev(r["chrf"] for r in group))


if __name__ == "__main__":
    main()
