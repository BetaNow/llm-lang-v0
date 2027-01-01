#!/bin/bash
set -e
export PATH=$HOME/.local/bin:$PATH
cd "$(dirname "$0")"
uv venv -p 3.12 .venv
. .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu128
uv pip install "transformers>=4.51" trl peft accelerate datasets matplotlib pytest z3-solver huggingface_hub
python -c "import torch,trl,transformers,peft;print(torch.__version__,torch.cuda.is_available(),torch.cuda.get_device_name(0),trl.__version__,transformers.__version__,peft.__version__)"
hf download Qwen/Qwen2.5-Coder-1.5B-Instruct || huggingface-cli download Qwen/Qwen2.5-Coder-1.5B-Instruct
echo SETUP_DONE
