"""
Model Evaluation Script for LoRA Fine-tuned Llama (Unsloth checkpoint)
Metrics: Precision, Recall, F1, BLEU-4, ROUGE-L

LoRA checkpoints need the BASE model + adapter loaded together via PEFT.
"""

import json
import torch
import numpy as np
import nltk
from pathlib import Path
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

nltk.download("punkt",     quiet=True)
nltk.download("punkt_tab", quiet=True)

BASE_DIR = Path(__file__).parent

# ═══════════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════════

BASE_MODEL      = "unsloth/Llama-3.2-3B-Instruct"

LORA_PATH       = str(BASE_DIR / "model" / "unsloth_Llama-3.2-3B-Instruct_1776877202" / "checkpoint-30")
TRAIN_DATA_PATH = str(BASE_DIR / "test.json")

# Column names in your dataset
INPUT_COLUMN  = "question"
OUTPUT_COLUMN = "answer"

# How much training data to use as test set (0.15 = 15%)
TEST_SPLIT = 0.15

# Max samples to evaluate (None = use full dataset)
MAX_EVAL_SAMPLES = None

# Generation settings
MAX_NEW_TOKENS = 256
TEMPERATURE    = 0.1

# ═══════════════════════════════════════════════════════════════


# ─── Load base model + LoRA adapter ──────────────────────────────────────────
def load_lora_model(base_model_id: str, lora_path: str):
    print(f"Loading base model : {base_model_id}")
    print(f"Loading LoRA adapter: {lora_path}\n")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype  = torch.float16 if torch.cuda.is_available() else torch.float32

    tokenizer = AutoTokenizer.from_pretrained(lora_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    base = AutoModelForCausalLM.from_pretrained(
        base_model_id,
        torch_dtype=dtype,
        device_map="auto" if torch.cuda.is_available() else "cpu",
    )

    # Merge LoRA adapter on top of base
    model = PeftModel.from_pretrained(base, lora_path)
    model.eval()

    print(f"Model ready on: {device}\n")
    return model, tokenizer, device


# ─── Load eval data (split from train) ───────────────────────────────────────
def load_eval_data(data_path, input_col, output_col, test_split):
    if data_path is None:
        print("⚠️  TRAIN_DATA_PATH not set — using 5 demo examples.")
        print("    Set TRAIN_DATA_PATH to your actual training file.\n")
        return [
            {input_col: "What is the capital of France?",    output_col: "The capital of France is Paris."},
            {input_col: "Explain gravity simply.",            output_col: "Gravity pulls objects toward each other."},
            {input_col: "What is 2 + 2?",                    output_col: "2 + 2 equals 4."},
            {input_col: "Name a planet in the solar system.", output_col: "Mars is a planet in the solar system."},
            {input_col: "What is photosynthesis?",            output_col: "Photosynthesis is how plants make food using sunlight."},
        ]

    from datasets import load_dataset, Dataset

    ext = Path(data_path).suffix.lower()
    if ext == ".jsonl":
        ds = load_dataset("json", data_files=data_path, split="train")
    elif ext == ".json":
        with open(data_path) as f:
            data = json.load(f)
        ds = Dataset.from_list(data if isinstance(data, list) else [data])
    elif ext == ".csv":
        ds = load_dataset("csv", data_files=data_path, split="train")
    else:
        raise ValueError(f"Unsupported format: {ext}")

    # Validate columns exist
    if input_col not in ds.column_names or output_col not in ds.column_names:
        raise KeyError(
            f"Columns not found in dataset!\n"
            f"  Looking for : '{input_col}' and '{output_col}'\n"
            f"  Available   : {ds.column_names}\n"
            f"  Fix INPUT_COLUMN / OUTPUT_COLUMN in CONFIG to match."
        )

    split = ds.train_test_split(test_size=test_split, seed=42)
    test  = split["test"]
    print(f"Dataset: {len(ds)} total | {len(test)} test samples\n")
    return [{input_col: r[input_col], output_col: r[output_col]} for r in test]


# ─── Inference ────────────────────────────────────────────────────────────────
def generate_response(model, tokenizer, prompt: str, device: str) -> str:
    messages = [{"role": "user", "content": prompt}]
    try:
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        text = f"<|user|>\n{prompt}\n<|assistant|>\n"

    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            temperature=TEMPERATURE,
            do_sample=TEMPERATURE > 0,
            pad_token_id=tokenizer.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ─── Metrics ─────────────────────────────────────────────────────────────────
def token_prf(pred: str, ref: str):
    p_tok = set(pred.lower().split())
    r_tok = set(ref.lower().split())
    if not p_tok or not r_tok:
        return 0.0, 0.0, 0.0
    common    = p_tok & r_tok
    precision = len(common) / len(p_tok)
    recall    = len(common) / len(r_tok)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return precision, recall, f1


def compute_bleu(preds, refs):
    smoothie = SmoothingFunction().method1
    return corpus_bleu(
        [[nltk.word_tokenize(r.lower())] for r in refs],
        [nltk.word_tokenize(p.lower()) for p in preds],
        smoothing_function=smoothie
    )


def compute_rouge(preds, refs):
    sc = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    return float(np.mean([sc.score(r, p)["rougeL"].fmeasure for p, r in zip(preds, refs)]))


# ─── Main ─────────────────────────────────────────────────────────────────────
def main():
    model, tokenizer, device = load_lora_model(BASE_MODEL, LORA_PATH)

    examples = load_eval_data(TRAIN_DATA_PATH, INPUT_COLUMN, OUTPUT_COLUMN, TEST_SPLIT)

    # Use full dataset when MAX_EVAL_SAMPLES is None
    if MAX_EVAL_SAMPLES is not None:
        examples = examples[:MAX_EVAL_SAMPLES]

    print(f"Evaluating {len(examples)} samples...\n")

    preds, refs = [], []
    Ps, Rs, Fs  = [], [], []

    for i, ex in enumerate(examples):
        prompt = ex[INPUT_COLUMN]
        ref    = ex[OUTPUT_COLUMN]
        pred   = generate_response(model, tokenizer, prompt, device)
        p, r, f = token_prf(pred, ref)

        preds.append(pred); refs.append(ref)
        Ps.append(p); Rs.append(r); Fs.append(f)

        print(f"[{i+1}/{len(examples)}]")
        print(f"  Prompt     : {prompt[:80]}...")
        print(f"  Reference  : {ref[:80]}...")
        print(f"  Predicted  : {pred[:80]}...")
        print(f"  P={p:.3f}  R={r:.3f}  F1={f:.3f}\n")

    bleu  = compute_bleu(preds, refs)
    rouge = compute_rouge(preds, refs)

    print("=" * 55)
    print("           EVALUATION RESULTS")
    print("=" * 55)
    print(f"  Samples evaluated  : {len(examples)}")
    print(f"  Token Precision    : {np.mean(Ps):.4f}")
    print(f"  Token Recall       : {np.mean(Rs):.4f}")
    print(f"  Token F1           : {np.mean(Fs):.4f}")
    print(f"  BLEU-4             : {bleu:.4f}")
    print(f"  ROUGE-L            : {rouge:.4f}")
    print("=" * 55)

    results = {
        "num_samples": len(examples),
        "precision": float(np.mean(Ps)),
        "recall":    float(np.mean(Rs)),
        "f1":        float(np.mean(Fs)),
        "bleu4":     float(bleu),
        "rougeL":    float(rouge),
        "details": [
            {"prompt": ex[INPUT_COLUMN], "reference": r, "prediction": p,
             "precision": pr, "recall": rc, "f1": f1}
            for ex, r, p, pr, rc, f1 in zip(examples, refs, preds, Ps, Rs, Fs)
        ]
    }

    output_path = BASE_DIR / "eval_results.json"
    with open(output_path, "w") as fp:
        json.dump(results, fp, indent=2)
    print(f"\nDetailed results saved → {output_path}")


if __name__ == "__main__":
    main()