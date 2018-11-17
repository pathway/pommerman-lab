while [ 1 ] ; do CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo40-ff030 TRAIN_REM:80 0  0.01 100; sleep 1; done

#  CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo40-ff030 EVAL_REND 0  0.01 100
