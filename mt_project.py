
import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
import sacrebleu
import torch
import torch.nn as nn
from datasets import DownloadConfig, get_dataset_config_names, load_dataset
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]


def set_seed(seed: int = 42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize_zh(text: str) -> List[str]:
    text = re.sub(r"\s+", "", text.strip())
    return list(text)


def tokenize_en(text: str) -> List[str]:
    text = text.lower().strip()
    text = re.sub(r"([.,!?;:()\"'])", r" \1 ", text)
    text = re.sub(r"\s+", " ", text)
    return text.split()


class Vocab:
    def __init__(self, stoi: Dict[str, int], itos: List[str]):
        self.stoi = stoi
        self.itos = itos
        self.pad_id = self.stoi[PAD]
        self.bos_id = self.stoi[BOS]
        self.eos_id = self.stoi[EOS]
        self.unk_id = self.stoi[UNK]

    @classmethod
    def build(cls, tokenized_texts: List[List[str]], min_freq: int = 2, max_size: int = 30000):
        counter = Counter()
        for toks in tokenized_texts:
            counter.update(toks)
        tokens = [tok for tok, freq in counter.items() if freq >= min_freq]
        tokens = sorted(tokens, key=lambda x: (-counter[x], x))
        tokens = tokens[: max_size - len(SPECIAL_TOKENS)]
        itos = SPECIAL_TOKENS + tokens
        stoi = {tok: i for i, tok in enumerate(itos)}
        return cls(stoi=stoi, itos=itos)

    def encode(self, tokens: List[str], add_bos_eos: bool = True) -> List[int]:
        ids = [self.stoi.get(t, self.unk_id) for t in tokens]
        if add_bos_eos:
            ids = [self.bos_id] + ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int], remove_special: bool = True) -> List[str]:
        tokens = [self.itos[i] if i < len(self.itos) else UNK for i in ids]
        if remove_special:
            tokens = [t for t in tokens if t not in SPECIAL_TOKENS]
        return tokens

    def to_json(self) -> Dict:
        return {"stoi": self.stoi, "itos": self.itos}

    @classmethod
    def from_json(cls, obj: Dict):
        return cls(stoi=obj["stoi"], itos=obj["itos"])


def build_demo_parallel_corpus(max_train: int, max_valid: int, max_test: int):
    base_pairs = [
        ("你好。", "hello ."),
        ("谢谢你。", "thank you ."),
        ("我爱自然语言处理。", "i love natural language processing ."),
        ("今天天气很好。", "the weather is nice today ."),
        ("我喜欢学习机器翻译。", "i like learning machine translation ."),
        ("他正在看书。", "he is reading a book ."),
        ("她昨天去了北京。", "she went to beijing yesterday ."),
        ("我们明天去学校。", "we will go to school tomorrow ."),
        ("这个模型可以翻译简单句子。", "this model can translate simple sentences ."),
        ("请打开窗户。", "please open the window ."),
        ("请关上门。", "please close the door ."),
        ("我不知道答案。", "i do not know the answer ."),
        ("这本书很有趣。", "this book is interesting ."),
        ("他不是老师。", "he is not a teacher ."),
        ("我没有时间。", "i do not have time ."),
        ("这个问题很难。", "this problem is difficult ."),
        ("机器翻译是自然语言处理的重要任务。", "machine translation is an important task in natural language processing ."),
        ("注意力机制可以帮助模型对齐词语。", "attention mechanism can help the model align words ."),
        ("长句子通常更难翻译。", "long sentences are usually harder to translate ."),
        ("成语和固定表达容易导致错误。", "idioms and fixed expressions can easily cause errors ."),
        ("虽然他很努力，但是结果并不理想。", "although he worked hard , the result was not ideal ."),
        ("如果明天下雨，我们就不去公园。", "if it rains tomorrow , we will not go to the park ."),
        ("我把苹果给了他。", "i gave the apple to him ."),
        ("她说她会按时完成任务。", "she said she would finish the task on time ."),
        ("这个系统仍然有很多不足。", "this system still has many limitations ."),
        ("训练损失正在下降。", "the training loss is decreasing ."),
        ("验证损失可以反映过拟合。", "validation loss can reflect overfitting ."),
        ("测试集用于评估模型性能。", "the test set is used to evaluate model performance ."),
        ("蓝色分数越高通常表示翻译越好。", "a higher bleu score usually means better translation ."),
        ("我们需要分析成功和失败案例。", "we need to analyze successful and failed cases ."),
        ("这个句子包含否定结构。", "this sentence contains a negative structure ."),
        ("代词指代有时会造成歧义。", "pronoun reference sometimes causes ambiguity ."),
        ("模型可能忽略句子的后半部分。", "the model may ignore the second half of the sentence ."),
        ("数据规模会影响模型效果。", "data size affects model performance ."),
        ("词表过小会产生未知词。", "a small vocabulary can produce unknown words ."),
        ("编码器读取源语言句子。", "the encoder reads the source sentence ."),
        ("解码器逐步生成目标语言。", "the decoder generates the target language step by step ."),
        ("热力图展示注意力权重。", "the heatmap shows attention weights ."),
        ("我们先跑通完整流程。", "we first run through the complete pipeline ."),
        ("之后再使用更大的公开语料库。", "then we use a larger public corpus ."),
    ]

    random.seed(42)
    repeated = []
    needed = max(max_train, 1) + max(max_valid, 1) + max(max_test, 1)
    while len(repeated) < needed:
        shuffled = base_pairs[:]
        random.shuffle(shuffled)
        repeated.extend(shuffled)

    train_pairs = repeated[:max_train] if max_train > 0 else repeated[:200]
    valid_start = len(train_pairs)
    valid_pairs = repeated[valid_start:valid_start + max_valid] if max_valid > 0 else repeated[valid_start:valid_start + 40]
    test_start = valid_start + len(valid_pairs)
    test_pairs = repeated[test_start:test_start + max_test] if max_test > 0 else repeated[test_start:test_start + 40]
    return train_pairs, valid_pairs, test_pairs


def build_dataset(max_train: int, max_valid: int, max_test: int):
    # Use HF mirror by default in mainland China and keep the script runnable if the network is unavailable.
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

    cfg_candidates = ["en-zh", "zh-en", "ar-zh", "ru-zh"]
    try:
        available = set(get_dataset_config_names("opus100"))
    except Exception as e:
        print(f"[dataset] cannot query opus100 configs: {type(e).__name__}. using built-in demo corpus.")
        return build_demo_parallel_corpus(max_train, max_valid, max_test)
    chosen_cfg = None
    for c in cfg_candidates:
        if c in available:
            chosen_cfg = c
            break
    if chosen_cfg is None:
        raise ValueError("No usable Chinese-related config found in opus100.")

    # More robust HF download on unstable networks. Use HF mirror by default in mainland China.
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
    download_cfg = DownloadConfig(max_retries=8)
    ds = None
    last_err = None
    for attempt in range(1, 6):
        try:
            ds = load_dataset("opus100", chosen_cfg, download_config=download_cfg)
            break
        except Exception as e:
            last_err = e
            wait_s = min(25, 3 * attempt)
            print(f"[dataset] download attempt {attempt}/5 failed: {type(e).__name__}. retry in {wait_s}s...")
            time.sleep(wait_s)
    if ds is None:
        print("[dataset] opus100 download failed, using built-in demo parallel corpus instead.")
        print("[dataset] demo corpus is enough to verify training/BLEU/attention pipeline; use OPUS100 again when network is available.")
        return build_demo_parallel_corpus(max_train, max_valid, max_test)

    def extract(split, limit):
        out = []
        for item in ds[split]:
            trans = item["translation"]
            # Keep project direction fixed as Chinese -> English.
            zh = trans.get("zh", "").strip()
            en = trans.get("en", "").strip()
            if not zh or not en:
                continue
            out.append((zh, en))
            if 0 < limit <= len(out):
                break
        return out

    train_pairs = extract("train", max_train)
    valid_pairs = extract("validation", max_valid)
    test_pairs = extract("test", max_test)
    return train_pairs, valid_pairs, test_pairs


def load_local_parallel_data(data_path: str, max_train: int, max_valid: int, max_test: int):
    pairs = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if "\t" in line:
                parts = line.split("\t")
            elif "," in line:
                parts = line.split(",", 1)
            else:
                continue
            if len(parts) < 2:
                continue
            zh = parts[0].strip()
            en = parts[1].strip()
            if zh and en:
                pairs.append((zh, en))

    if len(pairs) < 10:
        raise ValueError(f"Local data file has too few valid zh-en pairs: {len(pairs)}")

    random.seed(42)
    random.shuffle(pairs)
    train_n = min(max_train, len(pairs)) if max_train > 0 else int(len(pairs) * 0.8)
    remain = len(pairs) - train_n
    valid_n = min(max_valid, remain // 2) if max_valid > 0 else max(1, int(len(pairs) * 0.1))
    test_n = min(max_test, len(pairs) - train_n - valid_n) if max_test > 0 else len(pairs) - train_n - valid_n

    train_pairs = pairs[:train_n]
    valid_pairs = pairs[train_n:train_n + valid_n]
    test_pairs = pairs[train_n + valid_n:train_n + valid_n + test_n]
    if not valid_pairs:
        valid_pairs = train_pairs[: min(100, len(train_pairs))]
    if not test_pairs:
        test_pairs = valid_pairs[:]
    print(f"[dataset] loaded local parallel data: train={len(train_pairs)}, valid={len(valid_pairs)}, test={len(test_pairs)}")
    return train_pairs, valid_pairs, test_pairs


def load_parallel_files(src_path: str, tgt_path: str, max_train: int, max_valid: int, max_test: int):
    with open(src_path, "r", encoding="utf-8", errors="ignore") as f:
        src_lines = f.read().splitlines()
    with open(tgt_path, "r", encoding="utf-8", errors="ignore") as f:
        tgt_lines = f.read().splitlines()

    pairs = []
    for zh, en in zip(src_lines, tgt_lines):
        zh = zh.strip()
        en = en.strip()
        if zh and en:
            pairs.append((zh, en))

    if len(pairs) < 10:
        raise ValueError(f"Parallel files have too few valid zh-en pairs: {len(pairs)}")

    random.seed(42)
    random.shuffle(pairs)
    train_n = min(max_train, len(pairs)) if max_train > 0 else int(len(pairs) * 0.8)
    remain = len(pairs) - train_n
    valid_n = min(max_valid, remain // 2) if max_valid > 0 else max(1, int(len(pairs) * 0.1))
    test_n = min(max_test, len(pairs) - train_n - valid_n) if max_test > 0 else len(pairs) - train_n - valid_n

    train_pairs = pairs[:train_n]
    valid_pairs = pairs[train_n:train_n + valid_n]
    test_pairs = pairs[train_n + valid_n:train_n + valid_n + test_n]
    if not valid_pairs:
        valid_pairs = train_pairs[: min(100, len(train_pairs))]
    if not test_pairs:
        test_pairs = valid_pairs[:]
    print(f"[dataset] loaded parallel files: train={len(train_pairs)}, valid={len(valid_pairs)}, test={len(test_pairs)}")
    return train_pairs, valid_pairs, test_pairs


def filter_pairs_by_length(pairs: List[Tuple[str, str]], max_src_len: int = 120, max_tgt_len: int = 120):
    if max_src_len <= 0 and max_tgt_len <= 0:
        return pairs
    filtered = []
    for zh, en in pairs:
        src_ok = max_src_len <= 0 or len(tokenize_zh(zh)) <= max_src_len
        tgt_ok = max_tgt_len <= 0 or len(tokenize_en(en)) <= max_tgt_len
        if src_ok and tgt_ok:
            filtered.append((zh, en))
    return filtered


def load_aligned_pairs(src_path: str, tgt_path: str, limit: int = 0, max_src_len: int = 120, max_tgt_len: int = 120):
    with open(src_path, "r", encoding="utf-8", errors="ignore") as f:
        src_lines = f.read().splitlines()
    with open(tgt_path, "r", encoding="utf-8", errors="ignore") as f:
        tgt_lines = f.read().splitlines()

    pairs = []
    for zh, en in zip(src_lines, tgt_lines):
        zh = zh.strip()
        en = en.strip()
        src_ok = max_src_len <= 0 or len(tokenize_zh(zh)) <= max_src_len
        tgt_ok = max_tgt_len <= 0 or len(tokenize_en(en)) <= max_tgt_len
        if zh and en and src_ok and tgt_ok:
            pairs.append((zh, en))
        if limit > 0 and len(pairs) >= limit:
            break
    if len(pairs) < 1:
        raise ValueError(f"No valid aligned pairs loaded from {src_path} and {tgt_path}")
    return pairs


def load_official_parallel_splits(args, cfg):
    train_pairs = load_aligned_pairs(args.src_path, args.tgt_path, cfg.max_train, args.max_src_len, args.max_tgt_len)
    valid_pairs = load_aligned_pairs(args.valid_src_path, args.valid_tgt_path, cfg.max_valid, args.max_src_len, args.max_tgt_len)
    test_pairs = load_aligned_pairs(args.test_src_path, args.test_tgt_path, cfg.max_test, args.max_src_len, args.max_tgt_len)
    print(f"[dataset] loaded official splits: train={len(train_pairs)}, valid={len(valid_pairs)}, test={len(test_pairs)}")
    return train_pairs, valid_pairs, test_pairs


class TranslationDataset(Dataset):
    def __init__(self, pairs: List[Tuple[str, str]], src_vocab: Vocab, tgt_vocab: Vocab):
        self.items = []
        for zh, en in pairs:
            src_tokens = tokenize_zh(zh)
            tgt_tokens = tokenize_en(en)
            src_ids = src_vocab.encode(src_tokens, add_bos_eos=True)
            tgt_ids = tgt_vocab.encode(tgt_tokens, add_bos_eos=True)
            self.items.append((src_ids, tgt_ids, zh, en))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        return self.items[idx]


class TokenBatchSampler:
    def __init__(self, dataset: TranslationDataset, max_tokens: int, shuffle: bool = True):
        self.dataset = dataset
        self.max_tokens = max_tokens
        self.shuffle = shuffle

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)
        indices.sort(key=lambda i: max(len(self.dataset.items[i][0]), len(self.dataset.items[i][1])))

        batches = []
        current = []
        current_max = 0
        for idx in indices:
            src_ids, tgt_ids, _, _ = self.dataset.items[idx]
            item_len = max(len(src_ids), len(tgt_ids))
            projected_max = max(current_max, item_len)
            if current and projected_max * (len(current) + 1) > self.max_tokens:
                batches.append(current)
                current = [idx]
                current_max = item_len
            else:
                current.append(idx)
                current_max = projected_max
        if current:
            batches.append(current)
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        total = 0
        current_count = 0
        current_max = 0
        for src_ids, tgt_ids, _, _ in self.dataset.items:
            item_len = max(len(src_ids), len(tgt_ids))
            projected_max = max(current_max, item_len)
            if current_count and projected_max * (current_count + 1) > self.max_tokens:
                total += 1
                current_count = 1
                current_max = item_len
            else:
                current_count += 1
                current_max = projected_max
        return total + (1 if current_count else 0)


def collate_fn(batch, pad_id_src, pad_id_tgt):
    src_seqs, tgt_seqs, raw_src, raw_tgt = zip(*batch)
    src_max = max(len(x) for x in src_seqs)
    tgt_max = max(len(x) for x in tgt_seqs)

    src = torch.full((len(batch), src_max), pad_id_src, dtype=torch.long)
    tgt = torch.full((len(batch), tgt_max), pad_id_tgt, dtype=torch.long)
    src_lens = []
    tgt_lens = []
    for i, (s, t) in enumerate(zip(src_seqs, tgt_seqs)):
        src[i, : len(s)] = torch.tensor(s)
        tgt[i, : len(t)] = torch.tensor(t)
        src_lens.append(len(s))
        tgt_lens.append(len(t))
    return src, torch.tensor(src_lens), tgt, torch.tensor(tgt_lens), raw_src, raw_tgt


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hid_dim: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hid_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, src, src_lens):
        embedded = self.dropout(self.embedding(src))
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, src_lens.cpu(), batch_first=True, enforce_sorted=False
        )
        outputs, hidden = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(outputs, batch_first=True)
        return outputs, hidden


class AdditiveAttention(nn.Module):
    def __init__(self, hid_dim: int):
        super().__init__()
        self.W_h = nn.Linear(hid_dim, hid_dim, bias=False)
        self.W_s = nn.Linear(hid_dim, hid_dim, bias=False)
        self.v = nn.Linear(hid_dim, 1, bias=False)

    def forward(self, dec_hidden, enc_outputs, src_mask):
        # dec_hidden: [B, H], enc_outputs: [B, T, H]
        score = self.v(torch.tanh(self.W_h(enc_outputs) + self.W_s(dec_hidden).unsqueeze(1))).squeeze(-1)
        score = score.masked_fill(~src_mask, float("-inf"))
        attn = torch.softmax(score, dim=-1)
        context = torch.bmm(attn.unsqueeze(1), enc_outputs).squeeze(1)
        return context, attn


class Decoder(nn.Module):
    def __init__(self, vocab_size: int, emb_dim: int, hid_dim: int, dropout: float):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.attn = AdditiveAttention(hid_dim)
        self.gru = nn.GRU(emb_dim + hid_dim, hid_dim, batch_first=True)
        self.fc = nn.Linear(hid_dim * 2 + emb_dim, vocab_size)
        self.dropout = nn.Dropout(dropout)

    def forward(self, y_prev, hidden, enc_outputs, src_mask):
        # y_prev: [B]
        emb = self.dropout(self.embedding(y_prev)).unsqueeze(1)  # [B,1,E]
        dec_hidden = hidden[-1]  # [B,H]
        context, attn = self.attn(dec_hidden, enc_outputs, src_mask)
        rnn_input = torch.cat([emb, context.unsqueeze(1)], dim=-1)
        out, hidden = self.gru(rnn_input, hidden)
        out = out.squeeze(1)
        logits = self.fc(torch.cat([out, context, emb.squeeze(1)], dim=-1))
        return logits, hidden, attn


class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, pad_id_src: int):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.pad_id_src = pad_id_src

    def forward(self, src, src_lens, tgt, teacher_forcing_ratio=0.5):
        # tgt: [B, T]
        batch_size, tgt_len = tgt.shape
        vocab_size = self.decoder.fc.out_features
        outputs = torch.zeros(batch_size, tgt_len, vocab_size, device=src.device)

        enc_outputs, hidden = self.encoder(src, src_lens)
        src_mask = src != self.pad_id_src
        y_prev = tgt[:, 0]  # BOS
        for t in range(1, tgt_len):
            logits, hidden, _ = self.decoder(y_prev, hidden, enc_outputs, src_mask)
            outputs[:, t] = logits
            teacher_force = random.random() < teacher_forcing_ratio
            y_prev = tgt[:, t] if teacher_force else logits.argmax(dim=-1)
        return outputs

    @torch.no_grad()
    def translate(self, src, src_lens, bos_id, eos_id, max_len=60):
        self.eval()
        enc_outputs, hidden = self.encoder(src, src_lens)
        src_mask = src != self.pad_id_src
        y_prev = torch.full((src.size(0),), bos_id, dtype=torch.long, device=src.device)
        generated = [[bos_id] for _ in range(src.size(0))]
        all_attn = [[] for _ in range(src.size(0))]

        for _ in range(max_len):
            logits, hidden, attn = self.decoder(y_prev, hidden, enc_outputs, src_mask)
            y_prev = logits.argmax(dim=-1)
            for i in range(src.size(0)):
                generated[i].append(int(y_prev[i].item()))
                all_attn[i].append(attn[i].detach().cpu())
            if (y_prev == eos_id).all():
                break
        return generated, all_attn


@dataclass
class TrainConfig:
    emb_dim: int = 256
    hid_dim: int = 512
    dropout: float = 0.2
    batch_size: int = 64
    epochs: int = 10
    lr: float = 0.001
    clip: float = 1.0
    tf_ratio: float = 0.5
    min_freq: int = 2
    src_max_vocab: int = 8000
    tgt_max_vocab: int = 12000
    max_train: int = 30000
    max_valid: int = 2000
    max_test: int = 2000
    seed: int = 42


def build_vocabs(train_pairs: List[Tuple[str, str]], cfg: TrainConfig):
    src_tok = [tokenize_zh(zh) for zh, _ in train_pairs]
    tgt_tok = [tokenize_en(en) for _, en in train_pairs]
    src_vocab = Vocab.build(src_tok, min_freq=cfg.min_freq, max_size=cfg.src_max_vocab)
    tgt_vocab = Vocab.build(tgt_tok, min_freq=cfg.min_freq, max_size=cfg.tgt_max_vocab)
    return src_vocab, tgt_vocab


def run_train(args):
    cfg = TrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        max_train=args.max_train,
        max_valid=args.max_valid,
        max_test=args.max_test,
    )
    set_seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output_dir, exist_ok=True)

    if (
        getattr(args, "src_path", None)
        and getattr(args, "tgt_path", None)
        and getattr(args, "valid_src_path", None)
        and getattr(args, "valid_tgt_path", None)
        and getattr(args, "test_src_path", None)
        and getattr(args, "test_tgt_path", None)
    ):
        train_pairs, valid_pairs, test_pairs = load_official_parallel_splits(args, cfg)
    elif getattr(args, "src_path", None) and getattr(args, "tgt_path", None):
        train_pairs, valid_pairs, test_pairs = load_parallel_files(
            args.src_path, args.tgt_path, cfg.max_train, cfg.max_valid, cfg.max_test
        )
    elif getattr(args, "data_path", None):
        train_pairs, valid_pairs, test_pairs = load_local_parallel_data(
            args.data_path, cfg.max_train, cfg.max_valid, cfg.max_test
        )
    else:
        train_pairs, valid_pairs, test_pairs = build_dataset(cfg.max_train, cfg.max_valid, cfg.max_test)
    if args.resume_from:
        resume_ckpt = torch.load(args.resume_from, map_location=device)
        src_vocab = Vocab.from_json(resume_ckpt["src_vocab"])
        tgt_vocab = Vocab.from_json(resume_ckpt["tgt_vocab"])
        old_cfg = resume_ckpt.get("config", {})
        cfg.emb_dim = old_cfg.get("emb_dim", cfg.emb_dim)
        cfg.hid_dim = old_cfg.get("hid_dim", cfg.hid_dim)
        cfg.dropout = old_cfg.get("dropout", cfg.dropout)
        cfg.src_max_vocab = old_cfg.get("src_max_vocab", cfg.src_max_vocab)
        cfg.tgt_max_vocab = old_cfg.get("tgt_max_vocab", cfg.tgt_max_vocab)
        print(f"[train] resuming model weights and vocab from: {args.resume_from}")
    else:
        resume_ckpt = None
        src_vocab, tgt_vocab = build_vocabs(train_pairs, cfg)

    train_ds = TranslationDataset(train_pairs, src_vocab, tgt_vocab)
    valid_ds = TranslationDataset(valid_pairs, src_vocab, tgt_vocab)

    if args.max_tokens > 0:
        train_loader = DataLoader(
            train_ds,
            batch_sampler=TokenBatchSampler(train_ds, max_tokens=args.max_tokens, shuffle=True),
            collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id),
        )
        valid_loader = DataLoader(
            valid_ds,
            batch_sampler=TokenBatchSampler(valid_ds, max_tokens=args.max_tokens, shuffle=False),
            collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id),
        )
    else:
        train_loader = DataLoader(
            train_ds,
            batch_size=cfg.batch_size,
            shuffle=True,
            collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id),
        )
        valid_loader = DataLoader(
            valid_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            collate_fn=lambda b: collate_fn(b, src_vocab.pad_id, tgt_vocab.pad_id),
        )


    model = Seq2Seq(
        Encoder(len(src_vocab.itos), cfg.emb_dim, cfg.hid_dim, cfg.dropout),
        Decoder(len(tgt_vocab.itos), cfg.emb_dim, cfg.hid_dim, cfg.dropout),
        src_vocab.pad_id,
    ).to(device)
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=tgt_vocab.pad_id)

    history = {"train_loss": [], "valid_loss": []}
    best_valid = float("inf")
    best_path = os.path.join(args.output_dir, "best_model.pt")

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        train_loss = 0.0
        for src, src_lens, tgt, _, _, _ in tqdm(train_loader, desc=f"Train {epoch}"):
            src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
            optimizer.zero_grad()
            outputs = model(src, src_lens, tgt, teacher_forcing_ratio=cfg.tf_ratio)
            logits = outputs[:, 1:].reshape(-1, outputs.size(-1))
            labels = tgt[:, 1:].reshape(-1)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip)
            optimizer.step()
            train_loss += loss.item()
        train_loss /= max(len(train_loader), 1)

        model.eval()
        valid_loss = 0.0
        with torch.no_grad():
            for src, src_lens, tgt, _, _, _ in valid_loader:
                src, src_lens, tgt = src.to(device), src_lens.to(device), tgt.to(device)
                outputs = model(src, src_lens, tgt, teacher_forcing_ratio=0.0)
                logits = outputs[:, 1:].reshape(-1, outputs.size(-1))
                labels = tgt[:, 1:].reshape(-1)
                loss = criterion(logits, labels)
                valid_loss += loss.item()
        valid_loss /= max(len(valid_loader), 1)

        history["train_loss"].append(train_loss)
        history["valid_loss"].append(valid_loss)
        print(f"Epoch {epoch}: train={train_loss:.4f}, valid={valid_loss:.4f}")

        if valid_loss < best_valid:
            best_valid = valid_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "config": cfg.__dict__,
                    "src_vocab": src_vocab.to_json(),
                    "tgt_vocab": tgt_vocab.to_json(),
                },
                best_path,
            )

    with open(os.path.join(args.output_dir, "train_history.json"), "w", encoding="utf-8") as f:
        json.dump(history, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "test_pairs.json"), "w", encoding="utf-8") as f:
        json.dump([{"zh": zh, "en": en} for zh, en in test_pairs], f, ensure_ascii=False, indent=2)

    plt.figure(figsize=(8, 5))
    plt.plot(history["train_loss"], label="train_loss")
    plt.plot(history["valid_loss"], label="valid_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(args.output_dir, "loss_curve.png"), dpi=180)
    plt.close()
    print(f"Training done. Best model: {best_path}")
    print(f"Saved test size reference: {len(test_pairs)}")


def load_checkpoint(model_path: str, device):
    ckpt = torch.load(model_path, map_location=device)
    cfg = ckpt["config"]
    src_vocab = Vocab.from_json(ckpt["src_vocab"])
    tgt_vocab = Vocab.from_json(ckpt["tgt_vocab"])
    model = Seq2Seq(
        Encoder(len(src_vocab.itos), cfg["emb_dim"], cfg["hid_dim"], cfg["dropout"]),
        Decoder(len(tgt_vocab.itos), cfg["emb_dim"], cfg["hid_dim"], cfg["dropout"]),
        src_vocab.pad_id,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, src_vocab, tgt_vocab, cfg


def detok_en(tokens: List[str]) -> str:
    text = " ".join(tokens)
    text = re.sub(r"\s+([.,!?;:])", r"\1", text)
    text = re.sub(r"\s+'", "'", text)
    return text.strip()


@torch.no_grad()
def translate_one(model, src_vocab, tgt_vocab, text_zh: str, device, max_len=60):
    src_ids = src_vocab.encode(tokenize_zh(text_zh), add_bos_eos=True)
    src = torch.tensor([src_ids], dtype=torch.long, device=device)
    src_lens = torch.tensor([len(src_ids)], dtype=torch.long, device=device)
    generated, attn = model.translate(src, src_lens, tgt_vocab.bos_id, tgt_vocab.eos_id, max_len=max_len)
    out_ids = generated[0]
    if tgt_vocab.eos_id in out_ids:
        out_ids = out_ids[: out_ids.index(tgt_vocab.eos_id) + 1]
    out_tokens = tgt_vocab.decode(out_ids, remove_special=True)
    return out_tokens, attn[0], tokenize_zh(text_zh)


def run_eval(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab, cfg = load_checkpoint(args.model_path, device)
    model_dir = os.path.dirname(args.model_path)
    test_json = os.path.join(model_dir, "test_pairs.json")
    if os.path.exists(test_json):
        with open(test_json, "r", encoding="utf-8") as f:
            saved_rows = json.load(f)
        test_pairs = [(r["zh"], r["en"]) for r in saved_rows[: args.max_test]]
        print(f"[eval] using saved test split: {test_json}")
    else:
        print("[eval] saved test split not found; falling back to default dataset loader.")
        _, _, test_pairs = build_dataset(cfg["max_train"], cfg["max_valid"], args.max_test)

    refs = []
    hyps = []
    rows = []
    for zh, en in tqdm(test_pairs, desc="Eval"):
        out_tokens, _, _ = translate_one(model, src_vocab, tgt_vocab, zh, device=device)
        hyp = detok_en(out_tokens)
        refs.append(en.lower().strip())
        hyps.append(hyp)
        rows.append({"zh": zh, "ref": en, "hyp": hyp})

    bleu = sacrebleu.corpus_bleu(hyps, [refs])
    print(f"BLEU = {bleu.score:.2f}")

    os.makedirs(args.output_dir, exist_ok=True)
    with open(os.path.join(args.output_dir, "eval_predictions.json"), "w", encoding="utf-8") as f:
        json.dump(rows[:300], f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump({"bleu": bleu.score, "max_test": args.max_test}, f, ensure_ascii=False, indent=2)


def run_attention(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab, _ = load_checkpoint(args.model_path, device)
    out_tokens, attn_steps, src_tokens = translate_one(model, src_vocab, tgt_vocab, args.sentence, device=device)
    hyp = detok_en(out_tokens)
    print(f"Source: {args.sentence}")
    print(f"Hypothesis: {hyp}")

    if not attn_steps:
        return
    attn_mat = torch.stack(attn_steps, dim=0).numpy()  # [T_tgt, T_src]
    src_labels = [BOS] + src_tokens + [EOS]
    tgt_labels = out_tokens
    tgt_len = min(len(tgt_labels), attn_mat.shape[0])
    src_len = min(len(src_labels), attn_mat.shape[1])
    attn_mat = attn_mat[:tgt_len, :src_len]

    plt.figure(figsize=(max(8, src_len * 0.45), max(4, tgt_len * 0.45)))
    plt.imshow(attn_mat, aspect="auto", cmap="viridis")
    plt.colorbar()
    plt.xticks(range(src_len), src_labels[:src_len], rotation=60)
    plt.yticks(range(tgt_len), tgt_labels[:tgt_len])
    plt.xlabel("Source (Chinese tokens)")
    plt.ylabel("Target (English tokens)")
    plt.tight_layout()
    os.makedirs(args.output_dir, exist_ok=True)
    out_png = os.path.join(args.output_dir, "attention_map.png")
    plt.savefig(out_png, dpi=180)
    plt.close()
    print(f"Saved: {out_png}")


def run_cases(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, src_vocab, tgt_vocab, _ = load_checkpoint(args.model_path, device)

    cases = [
        "今天天气很好，我们去公园散步吧。",
        "虽然他很努力，但是结果并不理想。",
        "这句话非常非常非常长，因为它包含了许多修饰成分，并且还有转折，所以模型可能会出错。",
        "他说他没有不喜欢这个计划。",
        "画蛇添足并不是一个好主意。",
        "小王告诉小李他明天会迟到。",
    ]
    os.makedirs(args.output_dir, exist_ok=True)
    records = []
    for s in cases:
        out_tokens, _, _ = translate_one(model, src_vocab, tgt_vocab, s, device=device)
        hyp = detok_en(out_tokens)
        records.append({"source": s, "hypothesis": hyp})

    with open(os.path.join(args.output_dir, "case_outputs.json"), "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

    md_path = os.path.join(args.output_dir, "case_analysis_template.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# 案例分析模板\n\n")
        f.write("请结合 `case_outputs.json` 与注意力图完成如下分析。\n\n")
        for i, r in enumerate(records, 1):
            f.write(f"## 案例 {i}\n")
            f.write(f"- 中文输入：{r['source']}\n")
            f.write(f"- 模型输出：{r['hypothesis']}\n")
            f.write("- 期望翻译：（你填写）\n")
            f.write("- 判断：成功 / 失败 / 有趣现象（你填写）\n")
            f.write("- 原因分析（结合注意力与模型原理）：（你填写）\n\n")
    print(f"Saved: {md_path}")


def build_parser():
    parser = argparse.ArgumentParser("Simple zh-en MT project")
    sub = parser.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--output_dir", type=str, default="outputs")
    p_train.add_argument("--epochs", type=int, default=10)
    p_train.add_argument("--lr", type=float, default=0.001)
    p_train.add_argument("--resume_from", type=str, default=None, help="Checkpoint path to continue training from.")
    p_train.add_argument("--batch_size", type=int, default=64)
    p_train.add_argument("--max_train", type=int, default=30000)
    p_train.add_argument("--max_valid", type=int, default=2000)
    p_train.add_argument("--max_test", type=int, default=2000)
    p_train.add_argument("--data_path", type=str, default=None, help="Local zh-en TSV/CSV file. First column Chinese, second column English.")
    p_train.add_argument("--src_path", type=str, default=None, help="Local Chinese source file, one sentence per line.")
    p_train.add_argument("--tgt_path", type=str, default=None, help="Local English target file aligned with --src_path.")
    p_train.add_argument("--valid_src_path", type=str, default=None, help="Official validation Chinese source file.")
    p_train.add_argument("--valid_tgt_path", type=str, default=None, help="Official validation English target file.")
    p_train.add_argument("--test_src_path", type=str, default=None, help="Official test Chinese source file.")
    p_train.add_argument("--test_tgt_path", type=str, default=None, help="Official test English target file.")
    p_train.add_argument("--max_src_len", type=int, default=120, help="Filter out source sentences longer than this token length.")
    p_train.add_argument("--max_tgt_len", type=int, default=120, help="Filter out target sentences longer than this token length.")
    p_train.add_argument("--max_tokens", type=int, default=0, help="Use dynamic batches with at most this many padded tokens; 0 disables it.")

    p_eval = sub.add_parser("eval")
    p_eval.add_argument("--model_path", type=str, default="outputs/best_model.pt")
    p_eval.add_argument("--output_dir", type=str, default="outputs")
    p_eval.add_argument("--max_test", type=int, default=2000)

    p_attn = sub.add_parser("attention")
    p_attn.add_argument("--model_path", type=str, default="outputs/best_model.pt")
    p_attn.add_argument("--output_dir", type=str, default="outputs")
    p_attn.add_argument("--sentence", type=str, required=True)

    p_cases = sub.add_parser("cases")
    p_cases.add_argument("--model_path", type=str, default="outputs/best_model.pt")
    p_cases.add_argument("--output_dir", type=str, default="outputs")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    if args.command == "train":
        run_train(args)
    elif args.command == "eval":
        run_eval(args)
    elif args.command == "attention":
        run_attention(args)
    elif args.command == "cases":
        run_cases(args)
