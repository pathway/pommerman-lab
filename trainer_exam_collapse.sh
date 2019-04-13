#!/bin/bash
set -x

# ./trainer_exam.sh EVAL agent-ppo20...

agent=$2
lr=0.0001

regime=burn2-team-collapse
steps_k=80


if [[ "$1" == "STATS" ]]; then
	set +x
	while [ 1 ] ; do
		echo ""
		cat $agent/train_hist.csv | csvlook | head -n2
		cat $agent/train_hist.csv | csvlook | tail -n100
		sleep 5
	done
fi
# use std regime
if [[ "$1" == "EVAL" ]]; then
    mode=EVAL; CUD=""
	#regime=std
fi
if [[ "$1" == "EVAL_REND" ]]; then
    mode=EVAL_REND; CUD=""
	#regime=std
	#regime=team
fi

if [[ "$1" == "FPS" ]]; then
    mode=FPS; CUD="0"
fi


CUDA_VISIBLE_DEVICES="$CUD" python CIRRIC_indiv.py $agent $mode 0  $lr $steps_k $regime ;
sleep 1;

#CUDA_VISIBLE_DEVICES="" python CIRRIC_indiv.py ppo20-2018-11-08-Rwoodburn-2010 $mode 0  0.001 150 ; 
