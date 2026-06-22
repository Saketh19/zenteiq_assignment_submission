import sys
import jax
import os

# 1. Grab hardware target from command line
hardware_target = sys.argv[1].lower() if len(sys.argv) > 1 else "cpu"

# --- DYNAMIC HARDWARE ISOLATION ---
if hardware_target == "cpu":
    os.environ['JAX_PLATFORM_NAME'] = 'cpu'
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
elif hardware_target == "gpu":
    pass 
elif hardware_target == "tpu":
    try:
        import jax.tools.colab_tpu
        jax.tools.colab_tpu.setup_tpu()
    except Exception:
        pass

from absl import app
from maxtext.trainers.pre_train.train import main

target_length = sys.argv[2] if len(sys.argv) > 2 else "16"

print(f"🚀 Launching MaxText with max_target_length = {target_length}...")

sys.argv = [
    "run_qwen_0.6B.py",
    "src/maxtext/configs/base.yml",
    f"run_name=seq_len_{target_length}_{hardware_target.upper()}",
    "model_name=qwen3-0.6b",
    "dataset_type=synthetic",
    "steps=50",
    f"base_output_directory=logs/qwen_0.6B_{hardware_target.upper()}/",
    "per_device_batch_size=1",       
    f"max_target_length={target_length}",                
    "attention=dot_product",
    "enable_checkpointing=false",  
    "eval_interval=100",
    "eval_steps=0",
    "async_checkpointing=false"
]

if __name__ == "__main__":
    app.run(main)