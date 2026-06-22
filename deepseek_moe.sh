
##running on CPU
echo "🚀 Launching DeepSeek MoE on CPU..."
python3 runners/run_deepseek_moe.py cpu

##running on GPU
echo "🚀 Launching DeepSeek MoE on GPU..."
python3 runners/run_deepseek_moe.py gpu

##running on TPU
echo "🚀 Launching DeepSeek MoE on TPU..."
python3 runners/run_deepseek_moe.py tpu