import os
import sys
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

# 1. Grab target length and MLP dimension from command line
target_length = sys.argv[2] if len(sys.argv) > 2 else "16"
mlp_dim = sys.argv[3] if len(sys.argv) > 3 else "3584"


print(f"🚀 Launching {hardware_target.upper()} Benchmark -> Context: {target_length} | MLP: {mlp_dim}")

# 2. OVERWRITE system arguments for MaxText
sys.argv = [
    "run_qwen_1B.py",
    "src/maxtext/configs/base.yml",
    f"run_name=qwen_1B_{hardware_target}_{target_length}_{mlp_dim}",
    "model_name=qwen3-0.6b",
    "override_model_config=True",

    # --- DYNAMIC MODEL SCALE ARCHITECTURE ---
    f"base_mlp_dim={mlp_dim}",

    "dataset_type=synthetic",
    
    # --- REDUCED STEPS FOR CPU ---
    # CPUs are incredibly slow at LLM training. 
    # 5 steps are enough to capture the execution speed metrics.
    "steps=5", 
    f"base_output_directory=logs/qwen_1B_{hardware_target}_{target_length}_{mlp_dim}/",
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