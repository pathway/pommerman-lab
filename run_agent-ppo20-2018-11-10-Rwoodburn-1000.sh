set -x
#mode=TRAIN_LOC; CUD=""
mode=TRAIN_REM:50; CUD="0"
#mode=EVAL_REND; CUD=""
#mode=EVAL; CUD=""
#mode=FPS
while [ 1 ] ; do 
#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2010 $mode 0  0.001 150 ; 
#CUDA_VISIBLE_DEVICES="0" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2011-ffa-std $mode 0  0.0005 120 c0 ; 
#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2012-ffa-std--LR01 $mode 0  0.001 20 ; 

#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-10-Rwoodburn-1000 $mode 0  0.001 120 c1 ; 
#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-10-Rwoodburn-1010 $mode 0  0.0005 120 burn ; 

#CUDA_VISIBLE_DEVICES="$CUD" python CIRRIC_indiv.py ppo20-2018-11-10-Rwoodburn-1020 $mode 0  0.0005 120 c0 ; 
#CUDA_VISIBLE_DEVICES="$CUD" python CIRRIC_indiv.py ppo20-2018-11-10-Rwoodburn-1030 $mode 0  0.01 30 c1 ; 

CUDA_VISIBLE_DEVICES="$CUD" python CIRRIC_indiv.py ppo20-2018-11-10-Rwoodburn-1040 $mode 0  0.0005 100 c1 ; 
sleep 1; 
done
