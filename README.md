# Setting

### Miniforge
```
mkdir -p ~/miniforge3
wget https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O ~/miniforge3/miniforge.sh
bash ~/miniforge3/miniforge.sh -b -u -p ~/miniforge3
rm ~/miniforge3/miniforge.sh

source ~/miniforge3/bin/activate
conda init --all
```

### Setup
```
conda create -n gemma3_env python=3.9
conda activate gemma3_env
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install 'accelerate>=0.26.0'
pip install --upgrade jinja2
pip install --upgrade git+https://github.com/huggingface/transformers.git@v4.50.0
pip install --upgrade thinc spacy # in sentence split
python -m spacy download en_core_web_sm
```

# Dataset
### 1. SelfCheckGPT
- SELFCHECKGPT: Zero-Resource Black-Box Hallucination Detection for Generative Large Language Models, EMNLP 2023

### 2. SC-LLM
- Self-contradictory Hallucinations of Large Language Models: Evaluation, Detection and Mitigation, ICLR 2024

### 3. True-False
- The Internal State of an LLM Knows When It’s Lying, Findings of EMNLP 2023

# Test
You should do common sampling and try inference.

## 1. Common Sampling
```
cd common

MODEL_NAME="meta-llama/Meta-Llama-3.1-8B-Instruct"
LOCAL_PATH="../../models/meta-llama-3.1-8B-instruct"
MODEL_TYPE="llama"

python3 generate.py --model_name "$MODEL_NAME" --local_path "$LOCAL_PATH" --datapath ../dataset/selfcheckgpt.json --model_type "$MODEL_TYPE"
```
- concept_tokens
- look-ahead next sentences
- further next sentences
- context-response pair sentences
- current sentences

## 2. Inference
### Example
```
DATASET_PATH="dataset/selfcheckgpt.json"

MODEL_NAME="meta-llama/Meta-Llama-3.1-8B-Instruct"
LOCAL_PATH="../models/meta-llama-3.1-8B-instruct"
MODEL_TYPE="llama"

python3 test.py --model_name "$MODEL_NAME" --datapath "$DATASET_PATH" --local_path "$LOCAL_PATH" --method direct_context --model_type "$MODEL_TYPE" 
python3 test.py --model_name "$MODEL_NAME" --datapath "$DATASET_PATH" --local_path "$LOCAL_PATH" --method self_checkgpt --model_type "$MODEL_TYPE" 
python3 test.py --model_name "$MODEL_NAME" --datapath "$DATASET_PATH" --local_path "$LOCAL_PATH" --method sentence_contradiction_nod --model_type "$MODEL_TYPE"
```

# Result
Save path
- result/{dataname}/{LLM}-{method}-{num_w}\_{num_s}\_{num_e}\_{num_t}\_{num_c}.txt

parameter
- num_w: alternative context-response pair
- num_s: future sentence
- num_e: self-consistency
- num_t: lookahead turn
- num_c: current sentence

