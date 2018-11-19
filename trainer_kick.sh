#!/bin/bash
set -x

# ppo20-2018-11-10-Rwoodburn-1053
agent=ppo20-teamkick   # $2 #ppo20-2018-11-10-Rwoodburn-1053
agent=ppo20-teamkick3  # $2 #ppo20-2018-11-10-Rwoodburn-1053
agent=ppo20-teamkick3-bak3-imort02
agent=ppo20-teamkick3-bak3-imort03
agent=ppo20-kick-000
agent=ppo20-kick-000-megakick
#lr=0.0003
lr=0.0001

#regime=near-std
#regime=burn

regime=team-kick
regime=team-kick-immortron-self
regime=team-kick-immortron
regime=team-kick-megakick
#regime=solo-kick
#regime=team
#regime=bom
#regime=murd
#regime=c1
steps_k=80


if [[ "$1" == "STATS" ]]; then
	set +x
	while [ 1 ] ; do
		echo ""
		cat agent-$agent/train_hist.csv | csvlook | head -n2
		cat agent-$agent/train_hist.csv | csvlook | tail -n100
		sleep 5
	done
fi
if [[ "$1" == "TRAIN" ]]; then
    mode=TRAIN_REM:50; CUD="0"
fi
if [[ "$1" == "TRAIN_SM" ]]; then
    mode=TRAIN_REM:10; CUD="0"
fi
if [[ "$1" == "TRAIN_LOC" ]]; then
    mode=TRAIN_LOC; CUD="0";
    steps_k=1
fi
if [[ "$1" == "TRAIN_REND" ]]; then
    mode=EVAL_REND; CUD=""
    steps_k=1
fi

# use std regime
if [[ "$1" == "EVAL" ]]; then
    mode=EVAL; CUD=""
	#regime=std-autokick
fi
if [[ "$1" == "EVAL_REND" ]]; then
    mode=EVAL_REND; CUD=""
	#regime=std-autokick
	#regime=std-autokick
	#regime=std
	#regime=std
	#regime=team
fi

if [[ "$1" == "FPS" ]]; then
    mode=FPS; CUD="0"
fi


while [ 1 ] ; do 
	CUDA_VISIBLE_DEVICES="$CUD" python CIRRIC_indiv.py $agent $mode 0  $lr $steps_k $regime ; 
	sleep 1; 
done



#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2010 $mode 0  0.001 150 ; 
#CUDA_VISIBLE_DEVICES="0" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2011-ffa-std $mode 0  0.0005 120 c0 ; 
#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2012-ffa-std--LR01 $mode 0  0.001 20 ; 

#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-10-Rwoodburn-1000 $mode 0  0.001 120 c1 ; 
#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-10-Rwoodburn-1010 $mode 0  0.0005 120 burn ; 

#CUDA_VISIBLE_DEVICES="$CUD" python CIRRIC_indiv.py ppo20-2018-11-10-Rwoodburn-1020 $mode 0  0.0005 120 c0 ; 
#CUDA_VISIBLE_DEVICES="$CUD" python CIRRIC_indiv.py ppo20-2018-11-10-Rwoodburn-1030 $mode 0  0.01 30 c1 ; 

