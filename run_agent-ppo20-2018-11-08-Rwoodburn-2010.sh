set -x
#mode=TRAIN_LOC
mode=TRAIN_REM:50
#mode=EVAL_REND
#mode=FPS
while [ 1 ] ; do 
#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2010 $mode 0  0.001 150 ; 
#CUDA_VISIBLE_DEVICES="0" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2011-ffa-std $mode 0  0.0005 120 c0 ; 
#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2012-ffa-std--LR01 $mode 0  0.001 20 ; 
CUDA_VISIBLE_DEVICES="0" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2013-ffa-std $mode 0  0.0005 120 c0 ; 
sleep 1; 
done

