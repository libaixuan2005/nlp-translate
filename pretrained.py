import argparse
import json
import os
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import numpy as np
import sacrebleu
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


DEFAULT_MODEL = "Helsinki-NLP/opus-mt-tiny-zh-en"
FALLBACK_MODEL = "Helsinki-NLP/opus-mt_tiny_zho-eng"


def load_local_parallel_data(data_path: str, limit: int) -> List[Tuple[str, str]]:
    pairs = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split(",", 1)
            if len(parts) < 2:
                continue
            zh, en = parts[0].strip(), parts[1].strip()
            if zh and en:
                pairs.append((zh, en))
            if limit > 0 and len(pairs) >= limit:
                break
    return pairs


def load_model(model_name: str, device: torch.device):
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, attn_implementation="eager")
    except Exception:
        if model_name == FALLBACK_MODEL:
            raise
        tokenizer = AutoTokenizer.from_pretrained(FALLBACK_MODEL)
        model = AutoModelForSeq2SeqLM.from_pretrained(FALLBACK_MODEL, attn_implementation="eager")
    model.to(device)
    model.eval()
    return tokenizer, model


@torch.no_grad()
def translate_batch(tokenizer, model, sentences: List[str], device: torch.device, max_new_tokens: int = 80):
    inputs = tokenizer(sentences, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        num_beams=4,
    )
    texts = tokenizer.batch_decode(outputs, skip_special_tokens=True)
    return texts


@torch.no_grad()
def translate_one_with_attention(tokenizer, model, sentence: str, device: torch.device):
    inputs = tokenizer(sentence, return_tensors="pt", truncation=True, max_length=128).to(device)
    generated = model.generate(
        **inputs,
        max_new_tokens=80,
        num_beams=1,
        output_attentions=True,
        return_dict_in_generate=True,
    )
    translation = tokenizer.decode(generated.sequences[0], skip_special_tokens=True)

    decoder_input_ids = generated.sequences[:, :-1]
    out = model(
        **inputs,
        decoder_input_ids=decoder_input_ids,
        output_attentions=True,
        return_dict=True,
    )
    cross_attn = out.cross_attentions[-1][0].mean(dim=0).detach().cpu().numpy()
    src_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    tgt_tokens = tokenizer.convert_ids_to_tokens(generated.sequences[0][1:])
    return translation, src_tokens, tgt_tokens, cross_attn


def save_attention_plot(src_tokens, tgt_tokens, attn, output_path: str):
    attn = attn[: len(tgt_tokens), : len(src_tokens)]
    plt.figure(figsize=(max(8, len(src_tokens) * 0.55), max(5, len(tgt_tokens) * 0.35)))
    plt.imshow(attn, aspect="auto", cmap="viridis")
    plt.colorbar(label="attention weight")
    plt.xticks(np.arange(len(src_tokens)), src_tokens, rotation=45, ha="right", fontsize=8)
    plt.yticks(np.arange(len(tgt_tokens)), tgt_tokens, fontsize=8)
    plt.xlabel("Source tokens")
    plt.ylabel("Target tokens")
    plt.tight_layout()
    plt.savefig(output_path, dpi=180)
    plt.close()


def run_translate(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_model(args.model_name, device)
    text = translate_batch(tokenizer, model, [args.sentence], device)[0]
    print(text)


def run_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_model(args.model_name, device)
    pairs = load_local_parallel_data(args.data_path, args.limit)
    if not pairs:
        raise ValueError("No valid sentence pairs found. Expected zh<TAB>en per line.")

    hyps = []
    refs = []
    for i in range(0, len(pairs), args.batch_size):
        batch = pairs[i : i + args.batch_size]
        src = [x[0] for x in batch]
        ref = [x[1] for x in batch]
        hyps.extend(translate_batch(tokenizer, model, src, device))
        refs.extend(ref)
        print(f"translated {min(i + args.batch_size, len(pairs))}/{len(pairs)}")

    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "pretrained_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"bleu": bleu.score, "model": args.model_name, "test_size": len(pairs)}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "pretrained_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(
            [{"source": s, "reference": r, "hypothesis": h} for (s, r), h in zip(pairs, hyps)],
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"BLEU = {bleu.score:.2f}")


def run_attention(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_model(args.model_name, device)
    translation, src_tokens, tgt_tokens, attn = translate_one_with_attention(tokenizer, model, args.sentence, device)
    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "pretrained_attention_map.png")
    save_attention_plot(src_tokens, tgt_tokens, attn, out_path)
    with open(os.path.join(args.output_dir, "pretrained_attention_example.json"), "w", encoding="utf-8") as f:
        json.dump({"source": args.sentence, "translation": translation, "src_tokens": src_tokens, "tgt_tokens": tgt_tokens}, f, ensure_ascii=False, indent=2)
    print("translation:", translation)
    print("saved:", out_path)


def run_cases(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer, model = load_model(args.model_name, device)
    cases = [
        "你好。",
        "我不知道答案。",
        "虽然他很努力，但是结果并不理想。",
        "这句话非常非常非常长，因为它包含了许多修饰成分，并且还有转折，所以模型可能会出错。",
        "他说他没有不喜欢这个计划。",
        "画蛇添足并不是一个好主意。",
        "小王告诉小李他明天会迟到。",
    ]
    hyps = translate_batch(tokenizer, model, cases, device)
    records = [{"source": s, "hypothesis": h} for s, h in zip(cases, hyps)]
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "pretrained_case_outputs.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)
    for r in records:
        print(r["source"], "=>", r["hypothesis"])


def build_parser():
    parser = argparse.ArgumentParser("Pretrained OPUS-MT tiny zh-en evaluation")
    parser.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    sub = parser.add_subparsers(dest="command", required=True)

    p_trans = sub.add_parser("translate")
    p_trans.add_argument("--sentence", type=str, required=True)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--data_path", type=str, required=True)
    p_eval.add_argument("--output_dir", type=str, default="outputs_pretrained")
    p_eval.add_argument("--limit", type=int, default=1000)
    p_eval.add_argument("--batch_size", type=int, default=16)

    p_attn = sub.add_parser("attention")
    p_attn.add_argument("--sentence", type=str, required=True)
    p_attn.add_argument("--output_dir", type=str, default="outputs_pretrained")

    p_cases = sub.add_parser("cases")
    p_cases.add_argument("--output_dir", type=str, default="outputs_pretrained")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.command == "translate":
        run_translate(args)
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "attention":
        run_attention(args)
    elif args.command == "cases":
        run_cases(args)
