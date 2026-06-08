# 中英神经机器翻译系统：GRU+Attention 与 Marian Transformer 对比实验

本项目围绕中英神经机器翻译任务，构建了从传统循环神经网络到 Transformer 架构的完整实验流程。项目依次完成预训练模型探索、ManyThings 小规模自训练、OPUS100 复杂语料 GRU 基线实验、Marian Transformer 从零训练与多阶段增量微调，并提供 BLEU 量化评估、注意力可视化、案例分析和交互式翻译应用脚本。

项目整体流程如下：

```text
数据准备 -> 文本预处理 -> 模型训练 -> BLEU评估 -> 案例分析 -> 注意力可视化 -> 应用推理
```

---

## 1. 环境依赖

### 1.1 基础环境

建议使用如下环境运行本项目：

| 环境 | 版本 |
|---|---|
| Python | 3.10.x 或 3.11.x |
| CUDA | 11.8 或 12.x，若仅CPU运行可不安装CUDA |
| 操作系统 | Windows 10/11，Linux 亦可运行 |

本项目在 Windows 环境下完成主要实验，项目根目录示例为：

```text
d:/nlp
```

### 1.2 Python库依赖

建议安装以下依赖版本，以保证实验结果和代码接口尽可能可复现：

```text
torch==2.2.2
transformers==4.41.2
datasets==2.19.1
sacrebleu==2.4.2
sentencepiece==0.2.0
numpy==1.26.4
matplotlib==3.8.4
tqdm==4.66.4
accelerate==0.30.1
protobuf==4.25.3
```

如果使用 GPU 训练，请根据本机 CUDA 版本安装对应的 PyTorch。例如 CUDA 12.1 环境可使用：

```bash
pip install torch==2.2.2 --index-url https://download.pytorch.org/whl/cu121
```

然后安装其余依赖：

```bash
pip install transformers==4.41.2 datasets==2.19.1 sacrebleu==2.4.2 sentencepiece==0.2.0 numpy==1.26.4 matplotlib==3.8.4 tqdm==4.66.4 accelerate==0.30.1 protobuf==4.25.3
```

也可以将上述内容写入 `requirements.txt` 后执行：

```bash
pip install -r requirements.txt
```

### 1.3 虚拟环境创建示例

Windows PowerShell 下可执行：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 2. 项目文件说明

项目核心代码文件如下：

| 文件 | 作用 |
|---|---|
| `pretrained.py` | 调用开源 Marian 预训练模型完成翻译探索、案例输出和注意力可视化 |
| `mt_project.py` | GRU+Attention 模型核心实现，包含数据加载、词表构建、训练、评估、注意力图和案例分析 |
| `opus_train.py` | OPUS100 专用 GRU 基线实验入口，封装 OPUS100 官方 train/dev/test 文件路径 |
| `transformer_opus.py` | Transformer 实验通用工具，包含 OPUS100 数据读取、数据集封装、BLEU 计算、批量翻译和注意力可视化 |
| `transformer_scratch_opus.py` | 从零构建 Marian Transformer 并在 OPUS100 上训练、评估和推理 |
| `app_translate.py` | 最终模型的命令行翻译应用脚本，支持单句、交互式和文件批量翻译 |

---

## 3. 数据集准备

### 3.1 ManyThings 数据集

ManyThings 数据集用于小规模口语化短句翻译实验。项目中可使用本地整理后的中英平行文件：

```text
data/manythings_zh_en.tsv
```

该数据集主要用于验证 GRU+Attention 模型在简单短句场景下的训练可行性。

### 3.2 OPUS100 数据集

OPUS100 用于复杂正式文本翻译实验。请自行下载 OPUS100 中英平行语料，并按如下目录结构放置：

```text
opus-100-corpus/v1.0/supervised/en-zh/
├── opus.en-zh-train.zh
├── opus.en-zh-train.en
├── opus.en-zh-dev.zh
├── opus.en-zh-dev.en
├── opus.en-zh-test.zh
└── opus.en-zh-test.en
```

默认数据目录在 `opus_train.py`、`transformer_opus.py` 和 `transformer_scratch_opus.py` 中设置为：

```python
DEFAULT_DATA_DIR = "d:/nlp/opus-100-corpus/v1.0/supervised/en-zh"
```

如果数据路径不同，可以通过命令行参数 `--data_dir` 指定。

---

## 4. 运行指南

### 4.1 预训练模型探索实验

入口文件：

```text
pretrained.py
```

该脚本用于调用开源 Marian 预训练模型进行翻译测试、案例生成和注意力可视化。具体运行参数可在脚本内查看或根据实际模型路径调整。

---

### 4.2 ManyThings 上的 GRU+Attention 自训练实验

入口文件：

```text
mt_project.py
```

#### 训练模型

```bash
python mt_project.py train --data_path data/manythings_zh_en.tsv --output_dir outputs_manythings_25k --epochs 10 --batch_size 64 --max_train 25000 --max_valid 2000 --max_test 2000
```

常用参数说明：

| 参数 | 说明 |
|---|---|
| `--data_path` | 本地 TSV/CSV 平行语料文件路径 |
| `--output_dir` | 模型和结果输出目录 |
| `--epochs` | 训练轮数 |
| `--batch_size` | 批次大小 |
| `--max_train` | 最大训练样本数 |
| `--max_valid` | 最大验证样本数 |
| `--max_test` | 最大测试样本数 |

#### BLEU评估

```bash
python mt_project.py eval --model_path outputs_manythings_25k/best_model.pt --output_dir outputs_manythings_25k --max_test 2000
```

#### 注意力可视化

```bash
python mt_project.py attention --model_path outputs_manythings_25k/best_model.pt --output_dir outputs_manythings_25k --sentence "虽然他很努力，但是结果并不理想。"
```

#### 案例分析生成

```bash
python mt_project.py cases --model_path outputs_manythings_25k/best_model.pt --output_dir outputs_manythings_25k
```

---

### 4.3 OPUS100 上的 GRU 基线实验

入口文件：

```text
opus_train.py
```

该脚本是 OPUS100 专用实验入口，底层复用 `mt_project.py` 中的 GRU+Attention 模型和训练逻辑。

#### 训练 GRU 基线模型

```bash
python opus_train.py train --data_dir d:/nlp/opus-100-corpus/v1.0/supervised/en-zh --output_dir outputs_opus_official_50k_len80 --epochs 6 --batch_size 32 --lr 0.001 --max_train 50000 --max_valid 2000 --max_test 2000 --max_src_len 80 --max_tgt_len 80
```

#### 评估 GRU 基线模型

```bash
python opus_train.py eval --model_path outputs_opus_official_50k_len80/best_model.pt --output_dir outputs_opus_official_50k_len80 --max_test 2000
```

#### 生成注意力图

```bash
python opus_train.py attention --model_path outputs_opus_official_50k_len80/best_model.pt --output_dir outputs_opus_official_50k_len80 --sentence "我们支持该决议草案的通过。"
```

---

### 4.4 OPUS100 上的 Marian Transformer 从零训练实验

入口文件：

```text
transformer_scratch_opus.py
```

该脚本使用 `MarianConfig` 手动构建 Transformer 模型结构，并通过 `MarianMTModel(config)` 随机初始化参数，不加载预训练模型权重。

#### 100k 从零训练

```bash
python transformer_scratch_opus.py train --data_dir d:/nlp/opus-100-corpus/v1.0/supervised/en-zh --tokenizer_path d:/nlp/data/pretrained --output_dir outputs_scratch_transformer_100k --max_train 100000 --max_valid 2000 --max_test 2000 --epochs 5 --batch_size 4 --eval_batch_size 4 --grad_accum 8 --lr 5e-4 --num_beams 4 --fp16
```

#### 继续微调示例

在已有 checkpoint 或模型目录基础上继续训练时，可使用 `--resume_from` 参数：

```bash
python transformer_scratch_opus.py train --data_dir d:/nlp/opus-100-corpus/v1.0/supervised/en-zh --tokenizer_path d:/nlp/data/pretrained --output_dir outputs_scratch_transformer_200k_ft --max_train 200000 --max_valid 2000 --max_test 2000 --epochs 3 --batch_size 4 --eval_batch_size 4 --grad_accum 8 --lr 1e-4 --num_beams 4 --fp16 --resume_from outputs_scratch_transformer_100k/checkpoint-15625
```

实际实验中可继续扩展到 500k、800k、1M 等训练规模。

#### 评估 Transformer 模型

```bash
python transformer_scratch_opus.py eval --model_path outputs_scratch_transformer_1m_ft_e1 --output_dir outputs_scratch_transformer_1m_ft_e1 --max_test 2000 --batch_size 8 --num_beams 4
```

#### 单句翻译

```bash
python transformer_scratch_opus.py translate --model_path outputs_scratch_transformer_1m_ft_e1 --sentence "我们支持该决议草案的通过。" --num_beams 4
```

---

### 4.5 最终应用脚本

入口文件：

```text
app_translate.py
```

该脚本用于调用最终模型进行实际翻译，支持三种模式。

#### 单句翻译

```bash
python app_translate.py translate --sentence "我们支持该决议草案的通过。"
```

#### 交互式翻译

```bash
python app_translate.py interactive
```

#### 文件批量翻译

```bash
python app_translate.py file --input_file input.txt --output_file output.txt --output_format txt
```

---

## 5. 主要实验结果

本项目各阶段主要结果如下：

| 实验阶段 | 模型 | 数据集 | 训练规模 | BLEU |
|---|---|---|---|---|
| 小规模自训练 | GRU+Attention | ManyThings | 25k | 18.43 |
| 复杂语料基线 | GRU+Attention | OPUS100 | 50k | 6.46 |
| 从零训练 | Marian Transformer | OPUS100 | 100k | 22.19 |
| 增量微调 | Marian Transformer | OPUS100 | 200k | 25.25 |
| 增量微调 | Marian Transformer | OPUS100 | 500k | 26.38 |
| 增量微调 | Marian Transformer | OPUS100 | 800k | 27.42 |
| 最终模型 | Marian Transformer | OPUS100 | 1M | 28.34 |

实验结果表明，在 OPUS100 复杂正式语料中，Transformer 相比 GRU+Attention 具有明显性能优势；同时，随着训练数据规模从 100k 扩展到 1M，模型 BLEU 分数持续提升，说明数据规模扩充对模型泛化能力具有正向作用。

---

## 6. 项目亮点

本项目的主要工作与亮点如下：

1. **完整复现神经机器翻译实验流程**  
   项目覆盖数据读取、文本清洗、分词编码、模型训练、验证评估、BLEU计算、注意力可视化和实际推理应用，形成了较完整的中英机器翻译实验链路。

2. **构建 GRU+Attention 基线模型**  
   在 ManyThings 短句数据集上实现轻量级 Encoder-Decoder + Additive Attention 模型，验证基础 Seq2Seq 模型在小规模语料上的训练可行性。

3. **引入 OPUS100 复杂语料进行基线压力测试**  
   将相同 GRU+Attention 模型迁移到 OPUS100 正式复杂语料中，得到 BLEU 6.46 的基线结果，清晰暴露循环神经网络在长句、正式文本和低频实体场景下的局限性。

4. **从零构建 Marian Transformer 模型**  
   使用 `MarianConfig` 自定义 Transformer 结构参数，包括 4 层编码器、4 层解码器、`d_model=256`、4 个注意力头、`ffn_dim=1024` 和 `dropout=0.1`，避免预训练权重干扰，保证实验变量可控。

5. **采用多阶段增量训练策略**  
   按照 100k、200k、500k、800k、1M 的训练规模逐步扩展数据集，在本地有限硬件条件下稳定提升模型性能，最终达到 BLEU 28.34。

6. **结合案例分析与注意力可视化解释模型行为**  
   项目不仅报告 BLEU 分数，还对成功案例、失败案例和注意力对齐结果进行分析，展示模型在正式文本、文档编号、专有实体和长句翻译中的优缺点。

7. **提供可交互的实际翻译应用脚本**  
   通过 `app_translate.py` 支持单句翻译、交互式翻译和文件批量翻译，便于展示最终模型的实际调用效果。

---

## 7. 参考

本项目使用或参考了以下开源资源和工具：

1. OPUS100 数据集  
   https://opus.nlpl.eu/opus-100.php

2. HuggingFace Transformers  
   https://github.com/huggingface/transformers

3. HuggingFace Datasets  
   https://github.com/huggingface/datasets

4. MarianMT / Helsinki-NLP 预训练翻译模型  
   https://huggingface.co/Helsinki-NLP

5. sacreBLEU 机器翻译评估工具  
   https://github.com/mjpost/sacrebleu

6. PyTorch 深度学习框架  
   https://github.com/pytorch/pytorch

本项目中的 GRU+Attention、OPUS100 实验入口、Transformer 从零训练流程和最终应用脚本均为本项目自行实现；其中 Transformer 模型构建基于 HuggingFace `MarianMTModel` 和 `MarianConfig` 接口完成。

