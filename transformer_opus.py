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
from torch.utils.data import Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)


DEFAULT_DATA_DIR = "d:/nlp/opus-100-corpus/v1.0/supervised/en-zh"
DEFAULT_MODEL = "Helsinki-NLP/opus-mt_tiny_zho-eng"


def read_pairs(src_path: str, tgt_path: str, limit: int, max_src_chars: int, max_tgt_words: int) -> List[Tuple[str, str]]:
    pairs = []
    with open(src_path, "r", encoding="utf-8", errors="ignore") as fs, open(
        tgt_path, "r", encoding="utf-8", errors="ignore"
    ) as ft:
        for zh, en in zip(fs, ft):
            zh = zh.strip()
            en = en.strip()
            if not zh or not en:
                continue
            src_ok = max_src_chars <= 0 or len(zh) <= max_src_chars
            tgt_ok = max_tgt_words <= 0 or len(en.split()) <= max_tgt_words
            if src_ok and tgt_ok:
                pairs.append((zh, en))
            if limit > 0 and len(pairs) >= limit:
                break
    return pairs


def opus_paths(data_dir: str):
    return {
        "train_zh": os.path.join(data_dir, "opus.en-zh-train.zh"),
        "train_en": os.path.join(data_dir, "opus.en-zh-train.en"),
        "dev_zh": os.path.join(data_dir, "opus.en-zh-dev.zh"),
        "dev_en": os.path.join(data_dir, "opus.en-zh-dev.en"),
        "test_zh": os.path.join(data_dir, "opus.en-zh-test.zh"),
        "test_en": os.path.join(data_dir, "opus.en-zh-test.en"),
    }


class OpusDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], tokenizer, max_source_length: int, max_target_length: int):
        self.pairs = pairs
        self.tokenizer = tokenizer
        self.max_source_length = max_source_length
        self.max_target_length = max_target_length

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        src, tgt = self.pairs[idx]
        model_inputs = self.tokenizer(src, max_length=self.max_source_length, truncation=True)
        labels = self.tokenizer(text_target=tgt, max_length=self.max_target_length, truncation=True)
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs


def load_model_and_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name, attn_implementation="eager")
    return tokenizer, model


def compute_bleu_from_texts(preds: List[str], refs: List[str]):
    return sacrebleu.corpus_bleu(preds, [refs]).score


def run_train(args):
    set_seed(args.seed)
    paths = opus_paths(args.data_dir)
    tokenizer, model = load_model_and_tokenizer(args.model_name)

    train_pairs = read_pairs(paths["train_zh"], paths["train_en"], args.max_train, args.max_src_chars, args.max_tgt_words)
    valid_pairs = read_pairs(paths["dev_zh"], paths["dev_en"], args.max_valid, args.max_src_chars, args.max_tgt_words)
    test_pairs = read_pairs(paths["test_zh"], paths["test_en"], args.max_test, args.max_src_chars, args.max_tgt_words)
    print(f"[data] train={len(train_pairs)}, valid={len(valid_pairs)}, test={len(test_pairs)}")

    train_ds = OpusDataset(train_pairs, tokenizer, args.max_source_length, args.max_target_length)
    valid_ds = OpusDataset(valid_pairs, tokenizer, args.max_source_length, args.max_target_length)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    fp16 = torch.cuda.is_available() and args.fp16
    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        warmup_ratio=args.warmup_ratio,
        logging_steps=args.logging_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        predict_with_generate=True,
        generation_max_length=args.max_target_length,
        generation_num_beams=args.num_beams,
        fp16=fp16,
        report_to=[],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=valid_ds,
        tokenizer=tokenizer,
        data_collator=collator,
    )
    trainer.train(resume_from_checkpoint=args.resume_from if args.resume_from else None)
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    with open(os.path.join(args.output_dir, "test_pairs.json"), "w", encoding="utf-8") as f:
        json.dump([{"zh": z, "en": e} for z, e in test_pairs], f, ensure_ascii=False, indent=2)
    print(f"[saved] {args.output_dir}")


def batch_translate(tokenizer, model, sentences: List[str], device, batch_size: int, max_new_tokens: int, num_beams: int):
    outputs = []
    model.eval()
    for i in tqdm(range(0, len(sentences), batch_size), desc="Translate"):
        batch = sentences[i : i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
            )
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return outputs


def run_eval(args):
    tokenizer, model = load_model_and_tokenizer(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    test_json = os.path.join(args.model_path, "test_pairs.json")
    if os.path.exists(test_json):
        rows = json.load(open(test_json, "r", encoding="utf-8"))[: args.max_test]
        pairs = [(r["zh"], r["en"]) for r in rows]
    else:
        paths = opus_paths(args.data_dir)
        pairs = read_pairs(paths["test_zh"], paths["test_en"], args.max_test, args.max_src_chars, args.max_tgt_words)
    srcs = [x[0] for x in pairs]
    refs = [x[1] for x in pairs]
    hyps = batch_translate(tokenizer, model, srcs, device, args.batch_size, args.max_new_tokens, args.num_beams)
    bleu = compute_bleu_from_texts(hyps, refs)
    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "transformer_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"bleu": bleu, "test_size": len(pairs)}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "transformer_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(
            [{"zh": z, "ref": r, "hyp": h} for (z, r), h in zip(pairs, hyps)],
            f,
            ensure_ascii=False,
            indent=2,
        )
    print(f"BLEU = {bleu:.2f}")


def run_translate(args):
    tokenizer, model = load_model_and_tokenizer(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    hyp = batch_translate(tokenizer, model, [args.sentence], device, 1, args.max_new_tokens, args.num_beams)[0]
    print(hyp)


def run_attention(args):
    tokenizer, model = load_model_and_tokenizer(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    inputs = tokenizer(args.sentence, return_tensors="pt", truncation=True, max_length=256).to(device)
    with torch.no_grad():
        generated = model.generate(**inputs, max_new_tokens=args.max_new_tokens, num_beams=1)
        out = model(
            **inputs,
            decoder_input_ids=generated[:, :-1],
            output_attentions=True,
            return_dict=True,
        )
    translation = tokenizer.decode(generated[0], skip_special_tokens=True)
    cross = out.cross_attentions[-1][0].mean(dim=0).detach().cpu().numpy()
    src_tokens = tokenizer.convert_ids_to_tokens(inputs["input_ids"][0])
    tgt_tokens = tokenizer.convert_ids_to_tokens(generated[0][1:])
    cross = cross[: len(tgt_tokens), : len(src_tokens)]

    os.makedirs(args.output_dir, exist_ok=True)
    plt.figure(figsize=(max(8, len(src_tokens) * 0.45), max(5, len(tgt_tokens) * 0.35)))
    plt.imshow(cross, aspect="auto", cmap="viridis")
    plt.colorbar(label="attention weight")
    plt.xticks(np.arange(len(src_tokens)), src_tokens, rotation=45, ha="right", fontsize=8)
    plt.yticks(np.arange(len(tgt_tokens)), tgt_tokens, fontsize=8)
    plt.xlabel("Source tokens")
    plt.ylabel("Target tokens")
    plt.tight_layout()
    out_path = os.path.join(args.output_dir, "transformer_attention_map.png")
    plt.savefig(out_path, dpi=180)
    plt.close()
    with open(os.path.join(args.output_dir, "transformer_attention_example.json"), "w", encoding="utf-8") as f:
        json.dump({"source": args.sentence, "translation": translation, "src_tokens": src_tokens, "tgt_tokens": tgt_tokens}, f, ensure_ascii=False, indent=2)
    print("translation:", translation)
    print("saved:", out_path)


def build_parser():
    parser = argparse.ArgumentParser("Fine-tune Transformer/MarianMT on OPUS100 zh-en")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    p_train.add_argument("--model_name", type=str, default=DEFAULT_MODEL)
    p_train.add_argument("--output_dir", type=str, default="d:/nlp/outputs_transformer_opus")
    p_train.add_argument("--max_train", type=int, default=100000)
    p_train.add_argument("--max_valid", type=int, default=2000)
    p_train.add_argument("--max_test", type=int, default=2000)
    p_train.add_argument("--max_src_chars", type=int, default=0)
    p_train.add_argument("--max_tgt_words", type=int, default=0)
    p_train.add_argument("--max_source_length", type=int, default=256)
    p_train.add_argument("--max_target_length", type=int, default=128)
    p_train.add_argument("--epochs", type=float, default=3)
    p_train.add_argument("--batch_size", type=int, default=8)
    p_train.add_argument("--eval_batch_size", type=int, default=8)
    p_train.add_argument("--grad_accum", type=int, default=4)
    p_train.add_argument("--lr", type=float, default=3e-5)
    p_train.add_argument("--weight_decay", type=float, default=0.01)
    p_train.add_argument("--warmup_ratio", type=float, default=0.03)
    p_train.add_argument("--logging_steps", type=int, default=100)
    p_train.add_argument("--num_beams", type=int, default=4)
    p_train.add_argument("--fp16", action="store_true")
    p_train.add_argument("--resume_from", type=str, default=None)
    p_train.add_argument("--seed", type=int, default=42)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    p_eval.add_argument("--model_path", type=str, required=True)
    p_eval.add_argument("--output_dir", type=str, default="d:/nlp/outputs_transformer_opus")
    p_eval.add_argument("--max_test", type=int, default=2000)
    p_eval.add_argument("--max_src_chars", type=int, default=0)
    p_eval.add_argument("--max_tgt_words", type=int, default=0)
    p_eval.add_argument("--batch_size", type=int, default=16)
    p_eval.add_argument("--max_new_tokens", type=int, default=128)
    p_eval.add_argument("--num_beams", type=int, default=4)

    p_trans = sub.add_parser("translate")
    p_trans.add_argument("--model_path", type=str, required=True)
    p_trans.add_argument("--sentence", type=str, required=True)
    p_trans.add_argument("--max_new_tokens", type=int, default=128)
    p_trans.add_argument("--num_beams", type=int, default=4)

    p_attn = sub.add_parser("attention")
    p_attn.add_argument("--model_path", type=str, required=True)
    p_attn.add_argument("--sentence", type=str, required=True)
    p_attn.add_argument("--output_dir", type=str, default="d:/nlp/outputs_transformer_opus")
    p_attn.add_argument("--max_new_tokens", type=int, default=128)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.command == "train":
        run_train(args)
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "translate":
        run_translate(args)
    elif args.command == "attention":
        run_attention(args)
