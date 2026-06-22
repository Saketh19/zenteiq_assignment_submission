for hardware_target in cpu gpu tpu ; do 
  for mlp in 3584,5632,7680 ; do
    for seq_len in 16,32,64,128,256,512,1024,2048,4096 ; do
      echo "================================================================"
      echo "🧪 TESTING: MLP DIMENSION = $mlp | CONTEXT LENGTH = $seq_len  on $hardware_target"
      echo "================================================================"
      
      # Pass both configurations down to the execution script
      python3 runners/run_qwen_1.0b.py $hardware_target $seq_len $mlp
      
      echo "Finished test combination: MLP=$mlp, Seq=$seq_len"
      echo ""
    done
  done
done