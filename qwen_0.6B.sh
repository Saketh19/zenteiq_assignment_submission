for hardware_target in cpu gpu tpu ; do
  for seq_len in 16,32,64,128,256,512,1024,2048,4096 ; do
    echo "=========================================="
    echo "🧪 TESTING $hardware_target CONTEXT LENGTH: $seq_len"
    echo "=========================================="
    
    # Call the python script and pass the length as an argument
    python3 runners/run_qwen_0.6B.py $hardware_target $seq_len
    
    echo "Run for $seq_len on $hardware_target completed (or crashed)."
    echo ""
  done
done