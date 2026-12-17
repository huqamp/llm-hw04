"""Generate and extract numeric answers from Qwen3.5 or its adapter."""

import argparse
import json
from pathlib import Path

from score import extract_answer

MODEL_ID = "Qwen/Qwen3.5-0.8B"
MAX_NEW_TOKENS = 256
SYSTEM_PROMPT = (
    "Solve the math problem with concise calculations. "
    "Always give the final numeric answer on its own last line in the form #### <number>."
)


def read_jsonl(path):
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".part")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def load_tokenizer():
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def format_prompt(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": question}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )


def load_generator(adapter="none"):
    import torch
    from transformers import AutoModelForCausalLM

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=dtype).to(device)
    if adapter != "none":
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload(safe_merge=True)
    return model.eval(), load_tokenizer()


def generate(model, tokenizer, prompts, *, samples=1):
    import torch

    inputs = tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(model.device)
    options = {}
    if samples > 1:
        options.update(temperature=0.8, top_p=0.95, top_k=0)
    with torch.inference_mode():
        output = model.generate(
            **inputs, do_sample=samples > 1, num_return_sequences=samples,
            max_new_tokens=MAX_NEW_TOKENS, pad_token_id=tokenizer.pad_token_id, **options,
        )
    completion = output[:, inputs.input_ids.shape[1]:]
    return tokenizer.batch_decode(completion, skip_special_tokens=True)


def main():
    from tqdm.auto import tqdm

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    rows = read_jsonl(args.input)
    ids = [row["id"] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("The input contains duplicate question IDs.")
    destination = Path(args.output)
    partial = destination.with_suffix(".partial.jsonl")
    predictions = {row["id"]: row for row in read_jsonl(partial)} if partial.exists() else {}
    if not predictions.keys() <= set(ids):
        raise ValueError(f"The saved predictions in {partial} use different question IDs.")
    model, tokenizer = load_generator(args.adapter)
    prompts = [format_prompt(tokenizer, row["question"]) for row in rows]
    by_length = sorted(range(len(rows)), key=lambda index: len(prompts[index]))
    batches = range(0, len(rows), args.batch_size)
    for batch, start in enumerate(tqdm(batches, desc="Evaluating", mininterval=20), 1):
        indices = [index for index in by_length[start:start + args.batch_size] if ids[index] not in predictions]
        if not indices:
            continue
        replies = generate(model, tokenizer, [prompts[index] for index in indices])
        for index, reply in zip(indices, replies, strict=True):
            predictions[ids[index]] = {"id": ids[index], "text": reply, "answer": extract_answer(reply)}
        if batch % 5 == 0:
            write_jsonl(partial, (predictions[id_] for id_ in ids if id_ in predictions))
    write_jsonl(destination, (predictions[id_] for id_ in ids))
    partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
