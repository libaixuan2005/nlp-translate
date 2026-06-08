import argparse
import json
import os
from typing import List

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


DEFAULT_MODEL_PATH = r"d:\nlp\outputs_scratch_transformer_1m_ft_e1"


def load_model(model_path: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_path, attn_implementation="eager")
    model.to(device)
    model.eval()
    return tokenizer, model, device


@torch.no_grad()
def translate_batch(tokenizer, model, device, sentences: List[str], max_new_tokens: int, num_beams: int, batch_size: int):
    outputs = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        generated = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
        )
        outputs.extend(tokenizer.batch_decode(generated, skip_special_tokens=True))
    return outputs


def run_translate(args):
    tokenizer, model, device = load_model(args.model_path)
    results = translate_batch(
        tokenizer,
        model,
        device,
        [args.sentence],
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        batch_size=1,
    )
    print(results[0])


def run_interactive(args):
    tokenizer, model, device = load_model(args.model_path)
    print("中译英交互模式，输入空行退出。")
    while True:
        text = input("中文> ").strip()
        if not text:
            print("已退出。")
            break
        result = translate_batch(
            tokenizer,
            model,
            device,
            [text],
            max_new_tokens=args.max_new_tokens,
            num_beams=args.num_beams,
            batch_size=1,
        )[0]
        print(f"英文> {result}\n")


def run_file(args):
    tokenizer, model, device = load_model(args.model_path)
    with open(args.input_file, "r", encoding="utf-8") as f:
        sentences = [line.strip() for line in f if line.strip()]

    if not sentences:
        raise ValueError("输入文件中没有可翻译的内容。")

    outputs = translate_batch(
        tokenizer,
        model,
        device,
        sentences,
        max_new_tokens=args.max_new_tokens,
        num_beams=args.num_beams,
        batch_size=args.batch_size,
    )

    os.makedirs(os.path.dirname(args.output_file) or ".", exist_ok=True)

    if args.output_format == "txt":
        with open(args.output_file, "w", encoding="utf-8") as f:
            for src, hyp in zip(sentences, outputs):
                f.write(src + "\n")
                f.write(hyp + "\n\n")
    else:
        with open(args.output_file, "w", encoding="utf-8") as f:
            json.dump(
                [{"source": src, "translation": hyp} for src, hyp in zip(sentences, outputs)],
                f,
                ensure_ascii=False,
                indent=2,
            )

    print(f"已完成，共翻译 {len(sentences)} 条，输出文件：{args.output_file}")


def build_parser():
    parser = argparse.ArgumentParser("Practical zh-en translation app")
    parser.add_argument("--model_path", type=str, default=DEFAULT_MODEL_PATH)
    sub = parser.add_subparsers(dest="command", required=True)

    p_translate = sub.add_parser("translate")
    p_translate.add_argument("--sentence", type=str, required=True)
    p_translate.add_argument("--max_new_tokens", type=int, default=128)
    p_translate.add_argument("--num_beams", type=int, default=4)

    p_interactive = sub.add_parser("interactive")
    p_interactive.add_argument("--max_new_tokens", type=int, default=128)
    p_interactive.add_argument("--num_beams", type=int, default=4)

    p_file = sub.add_parser("file")
    p_file.add_argument("--input_file", type=str, required=True)
    p_file.add_argument("--output_file", type=str, required=True)
    p_file.add_argument("--output_format", type=str, choices=["txt", "json"], default="txt")
    p_file.add_argument("--batch_size", type=int, default=8)
    p_file.add_argument("--max_new_tokens", type=int, default=128)
    p_file.add_argument("--num_beams", type=int, default=4)

    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.command == "translate":
        run_translate(args)
    elif args.command == "interactive":
        run_interactive(args)
    elif args.command == "file":
        run_file(args)
