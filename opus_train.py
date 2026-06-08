"""OPUS100 zh-en training entrypoint.

This script keeps OPUS100 experiments separate from ManyThings commands while
reusing the GRU Encoder-Decoder + Attention implementation in mt_project.py.
Direction: Chinese -> English (.zh -> .en).
"""

import argparse
import os
from types import SimpleNamespace

from mt_project import run_attention, run_cases, run_eval, run_train


DEFAULT_DATA_DIR = "d:/nlp/opus-100-corpus/v1.0/supervised/en-zh"


def opus_paths(data_dir: str):
    return {
        "train_zh": os.path.join(data_dir, "opus.en-zh-train.zh"),
        "train_en": os.path.join(data_dir, "opus.en-zh-train.en"),
        "dev_zh": os.path.join(data_dir, "opus.en-zh-dev.zh"),
        "dev_en": os.path.join(data_dir, "opus.en-zh-dev.en"),
        "test_zh": os.path.join(data_dir, "opus.en-zh-test.zh"),
        "test_en": os.path.join(data_dir, "opus.en-zh-test.en"),
    }


def check_opus_files(data_dir: str):
    paths = opus_paths(data_dir)
    missing = [p for p in paths.values() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError("Missing OPUS100 files:\n" + "\n".join(missing))
    return paths


def make_train_args(args):
    paths = check_opus_files(args.data_dir)
    return SimpleNamespace(
        output_dir=args.output_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_train=args.max_train,
        max_valid=args.max_valid,
        max_test=args.max_test,
        data_path=None,
        src_path=paths["train_zh"],
        tgt_path=paths["train_en"],
        valid_src_path=paths["dev_zh"],
        valid_tgt_path=paths["dev_en"],
        test_src_path=paths["test_zh"],
        test_tgt_path=paths["test_en"],
        max_src_len=args.max_src_len,
        max_tgt_len=args.max_tgt_len,
        max_tokens=args.max_tokens,
        resume_from=args.resume_from,
    )


def run_opus_train(args):
    print("[opus] direction: zh -> en")
    print(f"[opus] data_dir: {args.data_dir}")
    if args.max_src_len <= 0 and args.max_tgt_len <= 0:
        print("[opus] length filtering: disabled; long sentences are kept")
    else:
        print(f"[opus] length filtering: src<={args.max_src_len}, tgt<={args.max_tgt_len}")
    if args.max_tokens > 0:
        print(f"[opus] dynamic token batching enabled: max_tokens={args.max_tokens}")
    run_train(make_train_args(args))


def run_opus_eval(args):
    check_opus_files(args.data_dir)
    run_eval(
        SimpleNamespace(
            model_path=args.model_path,
            output_dir=args.output_dir,
            max_test=args.max_test,
        )
    )


def run_opus_attention(args):
    run_attention(
        SimpleNamespace(
            model_path=args.model_path,
            output_dir=args.output_dir,
            sentence=args.sentence,
        )
    )


def run_opus_cases(args):
    run_cases(SimpleNamespace(model_path=args.model_path, output_dir=args.output_dir))


def build_parser():
    parser = argparse.ArgumentParser("OPUS100 zh-en experiment wrapper")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    p_train.add_argument("--output_dir", type=str, default="d:/nlp/outputs_opus")
    p_train.add_argument("--epochs", type=int, default=6)
    p_train.add_argument("--batch_size", type=int, default=32)
    p_train.add_argument("--lr", type=float, default=0.001)
    p_train.add_argument("--max_train", type=int, default=50000)
    p_train.add_argument("--max_valid", type=int, default=2000)
    p_train.add_argument("--max_test", type=int, default=2000)
    p_train.add_argument("--max_src_len", type=int, default=80)
    p_train.add_argument("--max_tgt_len", type=int, default=80)
    p_train.add_argument("--max_tokens", type=int, default=0)
    p_train.add_argument("--resume_from", type=str, default=None)

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--data_dir", type=str, default=DEFAULT_DATA_DIR)
    p_eval.add_argument("--model_path", type=str, required=True)
    p_eval.add_argument("--output_dir", type=str, default="d:/nlp/outputs_opus")
    p_eval.add_argument("--max_test", type=int, default=2000)

    p_attn = sub.add_parser("attention")
    p_attn.add_argument("--model_path", type=str, required=True)
    p_attn.add_argument("--output_dir", type=str, default="d:/nlp/outputs_opus")
    p_attn.add_argument("--sentence", type=str, required=True)

    p_cases = sub.add_parser("cases")
    p_cases.add_argument("--model_path", type=str, required=True)
    p_cases.add_argument("--output_dir", type=str, default="d:/nlp/outputs_opus")
    return parser


if __name__ == "__main__":
    cli_args = build_parser().parse_args()
    if cli_args.command == "train":
        run_opus_train(cli_args)
    elif cli_args.command == "eval":
        run_opus_eval(cli_args)
    elif cli_args.command == "attention":
        run_opus_attention(cli_args)
    elif cli_args.command == "cases":
        run_opus_cases(cli_args)
