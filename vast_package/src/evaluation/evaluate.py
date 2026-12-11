import argparse
import json
from pathlib import Path
from src.data.load_dataset import load_dataset
from src.inference.generate import generate
from src.evaluation.metrics import text_similarity

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/splits/validation.jsonl")
    parser.add_argument("--limit", type=int, default=50)
    args = parser.parse_args()

    rows = load_dataset(args.input).head(args.limit).to_dict("records")
    predictions = [generate(row["instruction"]) for row in rows]
    scores = [
        text_similarity(row["response"], prediction)
        for row, prediction in zip(rows, predictions)
    ]

    Path("results/metrics").mkdir(parents=True, exist_ok=True)
    Path("results/predictions").mkdir(parents=True, exist_ok=True)

    result = {"mean_text_similarity": sum(scores) / max(1, len(scores))}
    Path("results/metrics/evaluation.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(result)

if __name__ == "__main__":
    main()
