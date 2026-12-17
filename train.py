"""Collect DPO pairs or run a DPO/GRPO experiment on the supplied train split."""

import argparse
import json
import random
import time
from pathlib import Path

from predict import MODEL_ID, format_prompt, generate, load_generator, load_tokenizer, read_jsonl, write_jsonl
from score import extract_answer, is_correct

SAMPLES = 4


def save_metadata(path, values):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(values, indent=2) + "\n", encoding="utf-8")


def collect_pairs(args):
    import torch

    torch.manual_seed(args.seed)
    selected = random.Random(args.seed).sample(read_jsonl(args.train), args.examples)
    model, tokenizer = load_generator()
    pairs = []
    generated = 0
    started = time.perf_counter()
    for start in range(0, len(selected), 4):
        rows = selected[start:start + 4]
        prompts = [format_prompt(tokenizer, row["question"]) for row in rows]
        outputs = generate(model, tokenizer, prompts, samples=SAMPLES)
        if len(outputs) != SAMPLES * len(rows):
            raise RuntimeError("Generation returned a different number of completions than requested.")
        generated += len(outputs)
        for index, (row, prompt) in enumerate(zip(rows, prompts, strict=True)):
            completions = outputs[index * SAMPLES : (index + 1) * SAMPLES]
            correct = [text for text in completions if is_correct(text, row["answer"])]
            rejected = [text for text in completions if not is_correct(text, row["answer"])]
            if correct and rejected:
                rejected.sort(key=lambda text: extract_answer(text) is None)
                pairs.append({"id": row["id"], "prompt": prompt, "chosen": correct[0], "rejected": rejected[0]})
    if not pairs:
        raise RuntimeError("The sampled tasks did not yield any valid preference pairs.")
    output = Path(args.output)
    write_jsonl(output / "pairs.jsonl", pairs)
    write_jsonl(output / "selected_train.jsonl", selected)
    save_metadata(output / "collection.json", {
        "generations": generated, "pairs": len(pairs), "train_examples": len(selected),
        "generation_minutes": (time.perf_counter() - started) / 60,
    })


def adapter_config():
    from peft import LoraConfig

    return LoraConfig(
        task_type="CAUSAL_LM", r=8, lora_alpha=16, lora_dropout=0.05, target_modules="all-linear",
    )


def run_dpo(args):
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM
    from trl import DPOConfig, DPOTrainer

    collection = Path(args.collection)
    pairs = read_jsonl(collection / "pairs.jsonl")
    generation_budget = json.loads((collection / "collection.json").read_text())["generations"]
    config = DPOConfig(
        output_dir=args.output, beta=args.beta, learning_rate=5e-5, num_train_epochs=1,
        per_device_train_batch_size=2, gradient_accumulation_steps=2, max_length=512,
        fp16=True, bf16=False, seed=args.seed, save_strategy="no", logging_steps=1, report_to=[],
    )
    trainer = DPOTrainer(
        model=AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32),
        args=config, train_dataset=Dataset.from_list(pairs),
        processing_class=load_tokenizer(), peft_config=adapter_config(),
    )
    finish_training(trainer, args, lambda: generation_budget)


def run_grpo(args):
    import torch
    from datasets import Dataset
    from transformers import AutoModelForCausalLM
    from trl import GRPOConfig, GRPOTrainer

    collection = Path(args.collection)
    selected = read_jsonl(collection / "selected_train.jsonl")
    budget = json.loads((collection / "collection.json").read_text())["generations"]
    if budget % SAMPLES or budget != len(selected) * SAMPLES:
        raise ValueError("The DPO generation budget does not match the shared set of train tasks.")
    batch_size = args.grpo_batch_size
    if budget % batch_size:
        raise ValueError("The generation batch size must divide the DPO budget.")
    tokenizer = load_tokenizer()
    dataset = Dataset.from_list([
        {"prompt": format_prompt(tokenizer, row["question"]), "answer": row["answer"]}
        for row in selected
    ])
    generated = 0

    def numeric_reward(completions, answer, **kwargs):
        nonlocal generated
        generated += len(completions)
        return [float(is_correct(reply, expected)) for reply, expected in zip(completions, answer, strict=True)]

    config = GRPOConfig(
        output_dir=args.output, max_steps=budget // batch_size, num_generations=SAMPLES,
        per_device_train_batch_size=batch_size, gradient_accumulation_steps=1, num_iterations=1,
        max_completion_length=256, temperature=0.8, top_p=0.95,
        beta=args.beta, learning_rate=1e-5, fp16=True, bf16=False,
        seed=args.seed, save_strategy="no", logging_steps=1, report_to=[],
        use_vllm=False,
    )
    trainer = GRPOTrainer(
        model=AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32),
        args=config, reward_funcs=numeric_reward, train_dataset=dataset,
        processing_class=tokenizer, peft_config=adapter_config(),
    )

    def actual_budget():
        if generated != budget:
            raise RuntimeError(f"GRPO produced {generated} completions, expected {budget}.")
        return generated

    finish_training(trainer, args, actual_budget)


def finish_training(trainer, args, generation_count):
    import torch

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - started) / 60
    budget = generation_count()
    output = Path(args.output)
    trainer.save_model(str(output / "adapter"))
    save_metadata(output / "train_metrics.json", {
        "method": args.method, "beta": args.beta, "generations": budget,
        "train_minutes": elapsed, "log": trainer.state.log_history,
        "peak_memory_gb": torch.cuda.max_memory_allocated() / 1e9,
        "gpu": torch.cuda.get_device_name(0),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["pairs", "dpo", "grpo"])
    parser.add_argument("--train", default="data/train.jsonl")
    parser.add_argument("--examples", type=int, default=160)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True)
    parser.add_argument("--collection", default="runs/collection")
    parser.add_argument("--beta", type=float)
    parser.add_argument("--grpo-batch-size", type=int, choices=[4, 8], default=8)
    args = parser.parse_args()
    if not 1 <= args.examples <= 1000:
        parser.error("--examples must be between 1 and 1000.")
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("Training requires a CUDA GPU.")
    if args.method == "pairs":
        collect_pairs(args)
    elif args.method == "dpo":
        args.beta = 0.1 if args.beta is None else args.beta
        run_dpo(args)
    else:
        args.beta = 0.0 if args.beta is None else args.beta
        run_grpo(args)


if __name__ == "__main__":
    main()
