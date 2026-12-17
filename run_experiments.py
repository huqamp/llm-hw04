"""Run the DPO/GRPO comparison, a DPO beta ablation, and all required predictions."""

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path

from predict import load_tokenizer, read_jsonl
from score import score

HERE = Path(__file__).resolve().parent
COLUMNS = ("name", "method", "generations", "train_minutes", "dev_accuracy", "mean_answer_tokens")
VARIANTS = (("dpo", "dpo", 0.1), ("grpo", "grpo", 0.0), ("dpo_beta02", "dpo", 0.2))


def run(script, *arguments):
    subprocess.run([sys.executable, "-u", str(HERE / script), *map(str, arguments)], check=True)


def reward_curve(path, history):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    points = [(row["step"], row["reward"]) for row in history if "reward" in row and "step" in row]
    if not points:
        raise ValueError("GRPO metrics did not contain a reward curve.")
    steps, rewards = zip(*points)
    figure, axis = plt.subplots(figsize=(7.5, 4.25), layout="constrained")
    axis.plot(steps, rewards, color="#28637b", linewidth=1.4)
    axis.set(xlabel="Training step", ylabel="Mean numeric reward", ylim=(0, 1))
    axis.grid(alpha=0.2)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def train_variants(args, results):
    collection = results / "collection"
    if not (collection / "collection.json").exists():
        run(
            "train.py", "pairs", "--train", args.data / "train.jsonl",
            "--examples", args.train_examples, "--output", collection,
        )
    collection_metrics = json.loads((collection / "collection.json").read_text(encoding="utf-8"))
    if collection_metrics["train_examples"] != args.train_examples:
        raise ValueError("The saved DPO pairs use a different number of train tasks.")

    for name, method, beta in VARIANTS:
        directory = results / name
        if not (directory / "train_metrics.json").exists():
            print(f"Training {name}", flush=True)
            run(
                "train.py", method, "--collection", collection, "--output", directory,
                "--beta", beta, "--grpo-batch-size", args.grpo_batch_size,
            )

    grpo_metrics = json.loads((results / "grpo" / "train_metrics.json").read_text(encoding="utf-8"))
    reward_curve(results / "reward_curve.png", grpo_metrics["log"])


def evaluate(args, results):
    tokenizer = load_tokenizer()
    dev = read_jsonl(args.data / "dev.jsonl")
    records = []
    for name, method, _ in (("base", "base", None), *VARIANTS):
        directory = results / name
        adapter = "none" if name == "base" else directory / "adapter"
        dev_path = results / f"dev_answers_{name}.jsonl"
        if not dev_path.exists():
            run("predict.py", "--adapter", adapter, "--input", args.data / "dev.jsonl", "--output", dev_path)
        answers = {row["id"]: row for row in read_jsonl(dev_path)}
        dev_answers = [answers[row["id"]] for row in dev]
        evaluation = score(dev_answers, dev)
        counts = [len(tokens) for tokens in tokenizer(
            [row["text"] for row in dev_answers], add_special_tokens=False,
        ).input_ids]
        metrics = {"generations": 0, "train_minutes": 0}
        if name != "base":
            metrics = json.loads((directory / "train_metrics.json").read_text(encoding="utf-8"))
        records.append({
            "name": name, "method": method, "generations": metrics["generations"],
            "train_minutes": round(metrics["train_minutes"], 3),
            "dev_accuracy": round(evaluation["accuracy"], 6),
            "mean_answer_tokens": round(sum(counts) / len(counts), 2),
        })
        comparison = () if name == "base" else ("--base", results / "dev_answers_base.jsonl")
        run("score.py", "--pred", dev_path, "--ref", args.data / "dev.jsonl", *comparison)

    with (results / "experiments.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(records)

    for name in ("base", "dpo", "grpo"):
        adapter = "none" if name == "base" else results / name / "adapter"
        output = results / f"test_answers_{name}.jsonl"
        if not output.exists():
            run("predict.py", "--adapter", adapter, "--input", args.data / "test_inputs.jsonl", "--output", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--train-examples", type=int, default=160)
    parser.add_argument("--phase", choices=("all", "train", "eval"), default="all")
    parser.add_argument("--grpo-batch-size", type=int, choices=(4, 8), default=8)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase != "eval":
        train_variants(args, args.output)
    if args.phase != "train":
        evaluate(args, args.output)


if __name__ == "__main__":
    main()
