mode=TRAIN_REM:50
#mode=EVAL_REND
#mode=FPS
while [ 1 ] ; do 
CUDA_VISIBLE_DEVICES="0" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2000 $mode 0  0.001 150 ; 
sleep 1; 
done

