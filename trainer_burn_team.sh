set -x

# ppo20-2018-11-10-Rwoodburn-1053
agent=ppo20-starter #$2 #ppo20-2018-11-10-Rwoodburn-1053
agent=ppo20-starter-nufut-100 #$2 #ppo20-2018-11-10-Rwoodburn-1053
agent=ppo20-starter-nufut-101
agent=ppo20-starter-nufut-102
agent=ppo20-starter-nufut-105
agent=ppo20-burn-000
agent=ppo20-burn-001 # best perf
#agent=ppo20-burn-002
agent=ppo20-burn-003-self
agent=ppo20-burn-004-selfteam
agent=ppo20-burn-005-selfteam-002
agent=ppo20-burn-005-selfteam-003
agent=ppo20-burn-005-selfteam-006
agent=ppo20-burn-005-selfteam-007
agent=ppo20-burn-005-selfteam-010
agent=ppo20-burn-005-selfteam-011
agent=ppo20-burn-005-selfteam-012
agent=ppo20-burn-005-selfteam-010-001
agent=ppo20-burn-005-selfteam-012-001
agent=ppo20-burn-005-selfteam-012-001-kick
agent=ppo20-burn-005-selfteam-012-001
agent=ppo20-burn-005-selfteam-012-001-01
agent=ppo20-burn-005-selfteam-012-001-02
agent=ppo20-burn-005-selfteam-012-001-02-a1
agent=ppo20-burn-005-selfteam-012-001-02-a--cont-01

#lr=0.0003

lr=0.0001
lr=0.0001

#regime=near-std
regime=burn2
regime=burn2-team
#regime=burn2-team-kick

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
    mode=TRAIN_REM:60; CUD="0" ##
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

