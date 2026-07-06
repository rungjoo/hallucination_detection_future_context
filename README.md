# Enhancing Hallucination Detection via Future Context

Official code for the paper **"Enhancing Hallucination Detection via Future Context"** (Findings of ACL 2026).

- 📄 **Paper:** [ACL Anthology — 2026.findings-acl.35](https://aclanthology.org/2026.findings-acl.35/)
- 📝 **Blog (Korean):** [환각은 흔적을 남긴다: Future Context 기반 LLM 환각 검출 (CLOVA Tech Blog)](https://clova.ai/tech-blog/%ED%99%98%EA%B0%81%EC%9D%80-%ED%9D%94%EC%A0%81%EC%9D%84-%EB%82%A8%EA%B8%B4%EB%8B%A4-future-context-%EA%B8%B0%EB%B0%98-llm-%ED%99%98%EA%B0%81-%EA%B2%80%EC%B6%9C)

## Overview

Large Language Models (LLMs) are widely used to generate plausible text on online platforms without revealing the generation process. As users increasingly encounter such black-box outputs, detecting hallucinations has become a critical challenge.

We focus on hallucination detection for **black-box generators**. Motivated by the observation that **hallucinations, once introduced, tend to persist**, we sample **future contexts** — text continued from the target sentence. These sampled future contexts provide valuable clues for hallucination detection and can be effectively integrated with various sampling-based methods. We demonstrate consistent performance improvements across multiple methods using our proposed sampling approach.

## Repository Structure

```
.
├── common/                 # Common sampling stage (produces the "meta" evidence used by detection)
│   ├── generate.py         #   entry point: samples next/future/current sentences, responses, concepts
│   ├── common.py           #   sampling utilities
│   └── meta/               #   precomputed sampling outputs per dataset/model (included)
├── dataset/                # Benchmark datasets (JSON)
├── detection.py            # HallucinationCheck class: all detection methods
├── dataloader.py           # Dataset loaders (SelfCheckGPT / Self-Contradictory / True-False)
├── test.py                 # Detection entry point (reads meta files, writes results)
├── evaluation.ipynb        # Metric computation (F1, AUC-PR, AUC-ROC)
├── plot.ipynb              # Figures
├── analysis/               # Analysis notebooks and the hallucination-persistence study
└── requirements.txt
```

> The `common/meta/` directory already contains **precomputed sampling outputs** for the models reported in the paper (Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct, gemma-2-9b-it, gemma-3-12b-it), so you can run `test.py` directly without re-running the sampling stage.

## Setup

```bash
# (Optional) Miniforge
mkdir -p ~/miniforge3
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O ~/miniforge3/miniforge.sh
bash ~/miniforge3/miniforge.sh -b -u -p ~/miniforge3
rm ~/miniforge3/miniforge.sh
source ~/miniforge3/bin/activate
conda init --all

# Environment
conda create -n future_hd python=3.9
conda activate future_hd
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install 'accelerate>=0.26.0'
pip install --upgrade jinja2
pip install --upgrade git+https://github.com/huggingface/transformers.git@v4.50.0
pip install --upgrade thinc spacy   # for sentence splitting
python -m spacy download en_core_web_sm
```

A pinned dependency set is also provided in [`requirements.txt`](requirements.txt).

## Datasets

We evaluate on three black-box hallucination detection benchmarks (JSON files in [`dataset/`](dataset/)):

| Dataset | Reference |
| --- | --- |
| **SelfCheckGPT** | *SelfCheckGPT: Zero-Resource Black-Box Hallucination Detection for Generative LLMs*, EMNLP 2023 |
| **SC-LLM** (Self-Contradictory) | *Self-contradictory Hallucinations of LLMs: Evaluation, Detection and Mitigation*, ICLR 2024 |
| **True-False** | *The Internal State of an LLM Knows When It's Lying*, Findings of EMNLP 2023 |

## Usage

Detection runs in two stages: **(1) common sampling** to generate the evidence pool, then **(2) detection** using that evidence.

### 1. Common Sampling

Produces the per-example evidence written to `common/meta/{dataset}/`:
concept tokens, look-ahead next sentences, further next sentences, context–response pairs, and current sentences.
(Precomputed outputs for the paper's models are already included — skip this step to reproduce those results.)

```bash
cd common

MODEL_NAME="meta-llama/Meta-Llama-3.1-8B-Instruct"
LOCAL_PATH="../../models/meta-llama-3.1-8B-instruct"
MODEL_TYPE="llama"   # one of: llama | qwen | gemma | gemma3

python3 generate.py \
    --model_name "$MODEL_NAME" \
    --local_path "$LOCAL_PATH" \
    --datapath ../dataset/selfcheckgpt.json \
    --model_type "$MODEL_TYPE"
```

### 2. Detection

```bash
DATASET_PATH="dataset/selfcheckgpt.json"
MODEL_NAME="meta-llama/Meta-Llama-3.1-8B-Instruct"
LOCAL_PATH="../models/meta-llama-3.1-8B-instruct"
MODEL_TYPE="llama"

# Baselines
python3 test.py --model_name "$MODEL_NAME" --datapath "$DATASET_PATH" --local_path "$LOCAL_PATH" --model_type "$MODEL_TYPE" --method direct_context
python3 test.py --model_name "$MODEL_NAME" --datapath "$DATASET_PATH" --local_path "$LOCAL_PATH" --model_type "$MODEL_TYPE" --method self_checkgpt
python3 test.py --model_name "$MODEL_NAME" --datapath "$DATASET_PATH" --local_path "$LOCAL_PATH" --model_type "$MODEL_TYPE" --method sentence_contradiction_nod

# Our future-context variants (num_s = number of sampled future sentences)
python3 test.py --model_name "$MODEL_NAME" --datapath "$DATASET_PATH" --local_path "$LOCAL_PATH" --model_type "$MODEL_TYPE" --method future --num_s 4
python3 test.py --model_name "$MODEL_NAME" --datapath "$DATASET_PATH" --local_path "$LOCAL_PATH" --model_type "$MODEL_TYPE" --method self_checkgpt_future --num_w 4 --num_s 4
python3 test.py --model_name "$MODEL_NAME" --datapath "$DATASET_PATH" --local_path "$LOCAL_PATH" --model_type "$MODEL_TYPE" --method sentence_contradiction_nod_future --num_c 2 --num_s 4
```

### Detection Methods

Each method returns a score (`0` = hallucination, `0.5` = ambiguous, `1` = no hallucination), implemented in `HallucinationCheck` in [`detection.py`](detection.py).

| Category | Methods |
| --- | --- |
| Direct context | `direct_context` |
| SelfCheckGPT | `self_checkgpt`, `self_checkgpt_future`, `self_checkgpt_agg_future` |
| Sentence contradiction | `sentence_contradiction_nod`, `sentence_contradiction_nod_future`, `sentence_contradiction_nod_future_agg` |
| Future context (ours) | `future`, `future_agg`, `future_sample_turn`, `dfuture_sep`, `gdfuture_sep_g`, `gdfuture_sep_d` |

### Sampling Parameters

| Arg | Meaning | Default |
| --- | --- | --- |
| `--num_w` | # alternative context–response pairs | 4 |
| `--num_s` | # future sentences | 2 |
| `--num_e` | # self-consistency samples | 1 |
| `--num_t` | # look-ahead turns | 1 |
| `--num_c` | # current sentences | 1 |

## Results

Detection scores are written to:

```
result/{dataset}/{model}-{method}-{num_w}_{num_s}_{num_e}_{num_t}_{num_c}.txt
```

Use [`evaluation.ipynb`](evaluation.ipynb) to compute F1 / AUC-PR / AUC-ROC, and [`plot.ipynb`](plot.ipynb) to reproduce the figures.

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{lee-etal-2026-enhancing,
    title = "Enhancing Hallucination Detection via Future Context",
    author = "Lee, Joosung  and
      Park, Cheonbok  and
      Jo, Hwiyeol  and
      Kim, Jeonghoon  and
      Park, Joonsuk  and
      Yoo, Kang Min",
    editor = "Liakata, Maria  and
      Moreira, Viviane P.  and
      Zhang, Jiajun  and
      Jurgens, David",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2026",
    month = jul,
    year = "2026",
    address = "San Diego, California, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.findings-acl.35/",
    doi = "10.18653/v1/2026.findings-acl.35",
    pages = "731--749",
    ISBN = "979-8-89176-395-1"
}
```
