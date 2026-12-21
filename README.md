# W.A.R. — Tri-Modular LLM & Safety Architecture (~800M, Pure PyTorch)
About:

The W.A.R is a tri-modular architecture based on llama/qwen models, it use a SOTA architecure(state of art).
It is a tri-modular MoE, now, trained using 4.56 billion tokens.

-------------------------------------------------------------------------------
It now speak portuguese and english, but sub-trained(only one receptor made).
hiperparameters:
799 million(parameters)
tokenizer: qwen
context-lenght: 2048
d_models: 1536
num_heads: 12
n_blocks: 20
RoPE
Swiglu-FFN
RMSnorm
MHA
--------------------------------------------------------------------------------
languages and lib's:
python using:
matplotlib
os
pytorch
datasets
transformers
gc
math
---------------------------------------------------------------------------------
How i made:
I made the W.A.R on my own, but sometimes using LLM's because, i don't anyone to help me.
He was trained on modal free plan/kaggle free plan/colab pro(only 100 CU) 
Right now I'm having trouble finishing the training because of scale and money.
---------------------------------------------------------------------------------
how to use it:
(now use it only on linux):
  git clone https://github.com/guerrafelipe643-cloud/W.A.R.git
    cd W.A.R
    python3 -m venv .venv
    source .venv/bin/activate
    pip install torch transformers
    python3 forward/W.A.R-tests.py --ckpt models/WAR_receptor.pt
