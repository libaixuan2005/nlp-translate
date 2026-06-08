import argparse
import json
import os

import torch
from transformers import AutoTokenizer, MarianConfig, MarianMTModel, MarianTokenizer

from transformer_opus import (
    DEFAULT_DATA_DIR,
    OpusDataset,
    batch_translate,
    compute_bleu_from_texts,
    opus_paths,
    read_pairs,
)
from transformers import DataCollatorForSeq2Seq, Seq2SeqTrainer, Seq2SeqTrainingArguments, set_seed


DEFAULT_TOKENIZER = "d:/nlp/data/pretrained"


def build_scratch_model(tokenizer, args):
    vocab_size = len(tokenizer)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else vocab_size - 1
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 0
    decoder_start_id = pad_id
    config = MarianConfig(
        vocab_size=vocab_size,
        decoder_vocab_size=vocab_size,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
        bos_token_id=eos_id,
        forced_eos_token_id=eos_id,
        decoder_start_token_id=decoder_start_id,
        max_position_embeddings=args.max_position_embeddings,
        d_model=args.d_model,
        encoder_layers=args.encoder_layers,
        decoder_layers=args.decoder_layers,
        encoder_attention_heads=args.attention_heads,
        decoder_attention_heads=args.attention_heads,
        encoder_ffn_dim=args.ffn_dim,
        decoder_ffn_dim=args.ffn_dim,
        dropout=args.dropout,
        attention_dropout=args.attention_dropout,
        activation_dropout=args.activation_dropout,
        activation_function="relu",
        scale_embedding=True,
        share_encoder_decoder_embeddings=True,
    )
    return MarianMTModel(config)


def load_tokenizer(path: str):
    return MarianTokenizer.from_pretrained(path)


def load_splits(args):
    paths = opus_paths(args.data_dir)
    train_pairs = read_pairs(paths["train_zh"], paths["train_en"], args.max_train, args.max_src_chars, args.max_tgt_words)
    valid_pairs = read_pairs(paths["dev_zh"], paths["dev_en"], args.max_valid, args.max_src_chars, args.max_tgt_words)
    test_pairs = read_pairs(paths["test_zh"], paths["test_en"], args.max_test, args.max_src_chars, args.max_tgt_words)
    print(f"[data] train={len(train_pairs)}, valid={len(valid_pairs)}, test={len(test_pairs)}")
    return train_pairs, valid_pairs, test_pairs


def run_train(args):
    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    tokenizer = load_tokenizer(args.tokenizer_path)
    model = build_scratch_model(tokenizer, args)

    train_pairs, valid_pairs, test_pairs = load_splits(args)
    train_ds = OpusDataset(train_pairs, tokenizer, args.max_source_length, args.max_target_length)
    valid_ds = OpusDataset(valid_pairs, tokenizer, args.max_source_length, args.max_target_length)
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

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
        fp16=torch.cuda.is_available() and args.fp16,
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
    with open(os.path.join(args.output_dir, "scratch_config.json"), "w", encoding="utf-8") as f:
        json.dump(vars(args), f, ensure_ascii=False, indent=2)
    print(f"[saved] {args.output_dir}")


def run_eval(args):
    tokenizer = MarianTokenizer.from_pretrained(args.model_path)
    model = MarianMTModel.from_pretrained(args.model_path)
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
    with open(os.path.join(args.output_dir, "scratch_metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"bleu": bleu, "test_size": len(pairs)}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "scratch_predictions.json"), "w", encoding="utf-8") as f:
        json.dump([{"zh": z, "ref": r, "hyp": h} for (z, r), h in zip(pairs, hyps)], f, ensure_ascii=False, indent=2)
    print(f"BLEU = {bleu:.2f}")


def run_translate(args):
    tokenizer = MarianTokenizer.from_pretrained(args.model_path)
    model = MarianMTModel.from_pretrained(args.model_path)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    hyp = batch_translate(tokenizer, model, [args.sentence], device, 1, args.max_new_tokens, args.num_beams)[0]
    print(hyp)


def build_parser():
    parser = argparse.ArgumentParser("Train Marian Transformer from scratch on OPUS100 zh-en")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    p_train.add_argument("--tokenizer_path", type=str, default=DEFAULT_TOKENIZER)
    p_train.add_argument("--output_dir", type=str, default="d:/nlp/outputs_scratch_transformer_opus")
    p_train.add_argument("--max_train", type=int, default=20000)
    p_train.add_argument("--max_valid", type=int, default=1000)
    p_train.add_argument("--max_test", type=int, default=1000)
    p_train.add_argument("--max_src_chars", type=int, default=0)
    p_train.add_argument("--max_tgt_words", type=int, default=0)
    p_train.add_argument("--max_source_length", type=int, default=256)
    p_train.add_argument("--max_target_length", type=int, default=128)
    p_train.add_argument("--max_position_embeddings", type=int, default=256)
    p_train.add_argument("--d_model", type=int, default=256)
    p_train.add_argument("--encoder_layers", type=int, default=4)
    p_train.add_argument("--decoder_layers", type=int, default=4)
    p_train.add_argument("--attention_heads", type=int, default=4)
    p_train.add_argument("--ffn_dim", type=int, default=1024)
    p_train.add_argument("--dropout", type=float, default=0.1)
    p_train.add_argument("--attention_dropout", type=float, default=0.0)
    p_train.add_argument("--activation_dropout", type=float, default=0.0)
    p_train.add_argument("--epochs", type=float, default=3)
    p_train.add_argument("--batch_size", type=int, default=4)
    p_train.add_argument("--eval_batch_size", type=int, default=4)
    p_train.add_argument("--grad_accum", type=int, default=8)
    p_train.add_argument("--lr", type=float, default=5e-4)
    p_train.add_argument("--weight_decay", type=float, default=0.01)
    p_train.add_argument("--warmup_ratio", type=float, default=0.04)
    p_train.add_argument("--logging_steps", type=int, default=100)
    p_train.add_argument("--num_beams", type=int, default=4)
    p_train.add_argument("--fp16", action="store_true")
    p_train.add_argument("--resume_from", type=str, default=None)
    p_train.add_argument("--seed", type=int, default=42)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    p_eval.add_argument("--model_path", type=str, required=True)
    p_eval.add_argument("--output_dir", type=str, default="d:/nlp/outputs_scratch_transformer_opus")
    p_eval.add_argument("--max_test", type=int, default=1000)
    p_eval.add_argument("--max_src_chars", type=int, default=0)
    p_eval.add_argument("--max_tgt_words", type=int, default=0)
    p_eval.add_argument("--batch_size", type=int, default=8)
    p_eval.add_argument("--max_new_tokens", type=int, default=128)
    p_eval.add_argument("--num_beams", type=int, default=4)

    p_trans = sub.add_parser("translate")
    p_trans.add_argument("--model_path", type=str, required=True)
    p_trans.add_argument("--sentence", type=str, required=True)
    p_trans.add_argument("--max_new_tokens", type=int, default=128)
    p_trans.add_argument("--num_beams", type=int, default=4)
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.command == "train":
        run_train(args)
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "translate":
        run_translate(args)
