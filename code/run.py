"""Run the prompting and submission experiments on Kaggle or a CUDA machine."""
import argparse
import gc
import json
import re
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from pathlib import Path

import pandas as pd

MODEL_IDS = {
    "mamay": "INSAIT-Institute/MamayLM-Gemma-3-4B-IT-v1.0",
    "gemma": "google/gemma-3-4b-it",
}


def normalize(value):
    if value is None:
        return None
    text = str(value).strip().replace("−", "-").replace(",", ".")
    text = text.replace("\u00a0", " ").replace("\u202f", " ")
    text = text.replace("*", "").replace("`", "").strip()
    text = re.sub(r"(?<=\d)\s+(?=\d{3}(?:\D|$))", "", text)
    if re.fullmatch(r"[+-]?\d+\s*/\s*\d+", text):
        numerator, denominator = map(int, text.split("/"))
        return str(Fraction(numerator, denominator)) if denominator else None
    if not re.fullmatch(r"[+-]?\d+(?:\.\d+)?", text):
        return None
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    if number == 0:
        return "0"
    result = format(number, "f")
    return result.rstrip("0").rstrip(".") if "." in result else result


def extract_answer(output):
    lines = re.findall(
        r"^\s*\**\s*Відповідь\s*:\s*(.*?)\s*$", output,
        flags=re.IGNORECASE | re.MULTILINE,
    )
    candidate = lines[-1] if lines else output.strip()
    candidate = re.sub(r"^\s*число\s+", "", candidate, flags=re.IGNORECASE)
    return normalize(candidate.strip().rstrip(".!"))


def find_data(directory):
    if directory:
        path = Path(directory)
        if not all((path / x).is_file() for x in ("train.csv", "test.csv", "sample_submission.csv")):
            raise ValueError(f"Missing input CSV files in {path}")
        return path
    candidates = [p.parent for p in Path("/kaggle/input").rglob("sample_submission.csv")
                  if (p.parent / "train.csv").is_file() and (p.parent / "test.csv").is_file()]
    if len(candidates) != 1:
        raise ValueError(f"Specify --data; found {candidates}")
    return candidates[0]


def read_data(directory):
    root = find_data(directory)
    data = [pd.read_csv(root / name, dtype=str, keep_default_na=False)
            for name in ("train.csv", "test.csv", "sample_submission.csv")]
    train, test, sample = data
    if not test.id.is_unique or not sample.id.is_unique or set(test.id) != set(sample.id):
        raise ValueError("Test and sample IDs do not match")
    return train, test, sample


def make_prompts(train, validation):
    examples = train.drop(index=validation.index).sample(n=3, random_state=42)
    shots = "\n\n".join(f"Задача: {row.statement}\nВідповідь: {row.answer}"
                         for row in examples.itertuples())
    common = (" Використовуй крапку для десяткових чисел. "
              "Звичайні дроби записуй як скорочений дріб a/b.")
    return {
        "baseline": ("Розв’яжи задачу з математики українською. Коротко покажи обчислення. "
                     "В останньому рядку напиши «Відповідь: <число>» без одиниць виміру. "
                     "Якщо задача просить звичайний дріб, запиши його у форматі a/b "
                     "і скороти. Для десяткового дробу використовуй крапку."),
        "direct": ("Розв'яжи задачу. Дай тільки число в форматі «Відповідь: число». "
                   "Без одиниць виміру." + common),
        "reasoning": ("Розв'яжи задачу українською. Коротко покажи обчислення. "
                      "В останньому рядку напиши «Відповідь: число» без одиниць виміру." + common),
        "few_shot": ("Розв'яжи задачу за прикладами. В останньому рядку напиши "
                     "«Відповідь: число» без одиниць виміру.\n\n"
                     f"Приклади:\n{shots}" + common),
    }


def load_model(model_id):
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer, BitsAndBytesConfig
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_use_double_quant=True,
                               bnb_4bit_compute_dtype=torch.float32)
    model = AutoModelForImageTextToText.from_pretrained(
        model_id, quantization_config=quant, dtype=torch.float32, device_map="balanced"
    ).eval()
    return model, tokenizer


def run_generation(model, tokenizer, frame, prompt, checkpoint, batch_size):
    import torch
    identity = {"ids": frame.id.tolist(), "prompt": prompt,
                "model": model.name_or_path, "max_new_tokens": 192}
    if checkpoint.exists():
        state = json.loads(checkpoint.read_text(encoding="utf-8"))
        if state["identity"] != identity:
            raise ValueError(f"Checkpoint does not match this run: {checkpoint}")
        records = state["records"]
    else:
        records = []
    if len(records) > len(frame):
        raise ValueError("Too many records in checkpoint")
    if [record["id"] for record in records] != frame.id.tolist()[:len(records)]:
        raise ValueError("Checkpoint records do not match input order")
    for start in range(len(records), len(frame), batch_size):
        rows = frame.iloc[start:start + batch_size]
        prompts = [tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt + "\n\nЗадача:\n" + statement}],
            tokenize=False, add_generation_prompt=True,
        ) for statement in rows.statement]
        inputs = tokenizer(prompts, padding=True, add_special_tokens=False,
                           return_tensors="pt").to(model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_new_tokens=192, do_sample=False,
                                       pad_token_id=tokenizer.pad_token_id)
        outputs = tokenizer.batch_decode(generated[:, inputs["input_ids"].shape[1]:],
                                         skip_special_tokens=True)
        if len(outputs) != len(rows):
            raise RuntimeError("Model returned an unexpected number of answers")
        for task_id, output in zip(rows.id, outputs):
            records.append({"id": task_id, "prediction": extract_answer(output), "output": output})
        temporary = checkpoint.with_suffix(".tmp")
        temporary.write_text(json.dumps({"identity": identity, "records": records},
                                        ensure_ascii=False), encoding="utf-8")
        temporary.replace(checkpoint)
        print(f"{checkpoint.name}: {len(records)}/{len(frame)}", flush=True)
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["validation", "baseline", "retry"], required=True)
    parser.add_argument("--data", help="directory with train.csv, test.csv and sample_submission.csv")
    parser.add_argument("--out", default="/kaggle/working/hw4")
    parser.add_argument("--baseline", help="existing baseline submission for retry mode")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--validation-size", type=int, default=60)
    args = parser.parse_args()
    if args.batch_size < 1:
        raise ValueError("Batch size must be positive")
    train, test, sample = read_data(args.data)
    validation = train.sample(n=args.validation_size, random_state=42)
    prompts = make_prompts(train, validation)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == "validation":
        for name, model_id in MODEL_IDS.items():
            model, tokenizer = load_model(model_id)
            for strategy in ("direct", "reasoning", "few_shot"):
                records = run_generation(model, tokenizer, validation, prompts[strategy],
                                         out / f"{name}_{strategy}.json", args.batch_size)
                rows = validation[["id", "skill", "answer"]].merge(
                    pd.DataFrame(records), on="id", validate="one_to_one")
                rows["expected"] = rows.answer.map(normalize)
                rows["correct"] = rows.prediction.notna() & rows.prediction.eq(rows.expected)
                rows.to_csv(out / f"{name}_{strategy}.csv", index=False)
                print(name, strategy, "accuracy", rows.correct.mean(),
                      "unparsed", rows.prediction.isna().sum())
                print(rows.groupby("skill").correct.agg(["count", "mean"]).to_string())
            del model, tokenizer
            gc.collect()
            import torch
            torch.cuda.empty_cache()
        return
    model, tokenizer = load_model(MODEL_IDS["mamay"])
    if args.mode == "baseline":
        records = run_generation(model, tokenizer, test, prompts["baseline"],
                                 out / "baseline_progress.json", args.batch_size)
        by_id = {row["id"]: row["prediction"] or "0" for row in records}
    else:
        if not args.baseline:
            raise ValueError("--baseline is required for retry mode")
        base = pd.read_csv(args.baseline, dtype=str, keep_default_na=False)
        if list(base.columns) != ["id", "answer"] or not base.id.is_unique or set(base.id) != set(test.id):
            raise ValueError("Baseline submission IDs or columns do not match test.csv")
        by_id = dict(zip(base.id, base.answer))
        zeros = test[test.id.map(by_id).eq("0")]
        records = run_generation(model, tokenizer, zeros, prompts["few_shot"],
                                 out / "retry_progress.json", args.batch_size)
        by_id.update({row["id"]: row["prediction"] for row in records if row["prediction"] is not None})
    result = sample[["id"]].copy()
    result["answer"] = result.id.map(by_id)
    if result.answer.isna().any() or not result.answer.str.fullmatch(r"-?\d+(?:\.\d+|/\d+)?").all():
        raise ValueError("Invalid submission answers")
    path = out / f"submission_{args.mode}.csv"
    result.to_csv(path, index=False)
    print(f"Wrote {len(result)} rows to {path}")


if __name__ == "__main__":
    main()
