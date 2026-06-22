import sys
import os
import jax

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

print(f"✅ JAX Target: {hardware_target.upper()} | Cores Detected: {len(jax.devices())}")

def train(argv):
    sys.argv = [
        "run_deepseek_moe.py",
        "src/maxtext/configs/base.yml",
        f"run_name=deepseek_moe_max_1B_{hardware_target}",
        "model_name=default",
        "override_model_config=True",

        # --- THE MAXIMIZED SUB-1B ARCHITECTURE ---
        "base_num_decoder_layers=8",       # Increased from 6
        "base_emb_dim=1024",
        "base_mlp_dim=4096",               # Matches the MoE dim for consistency
        
        # --- MIXTURE OF EXPERTS CONFIG ---
        "num_experts=8",
        "num_experts_per_tok=2", 
        "base_moe_mlp_dim=4096",           # Widened the experts significantly

        "dataset_type=synthetic",
        "steps=50", 
        f"base_output_directory=logs/DeepSeek_MoE_MAX_{hardware_target.upper()}/",
        "per_device_batch_size=1",       
        "max_target_length=128",           # Keep at 128 so the CPU run doesn't crash
        
        f"dtype={'bfloat16' if hardware_target != 'cpu' else 'float32'}",                 
        "attention=dot_product",
        "enable_checkpointing=false",  
        "eval_interval=100",
        "eval_steps=0",
        "async_checkpointing=false"
    ]
    main(sys.argv)

if __name__ == "__main__":
    app.run(train)