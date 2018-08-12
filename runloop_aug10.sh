set -x

alg=ppo
#envlabel=PommeFFACompetitionPO-v0
envlabel=PommeFFACompetitionPO-v0

opp=agents.RandomAgent
#python train_tf_adaptive.py  --agents=tensorforce::$alg,test::$opp,test::$opp,test::$opp  --config=$envlabel

while [ 1 ] ; do
sleep 1
opp=agents.RandomAgent
#oppadv=agents.RandomAgent
oppadv=agents.SimpleAgent

#opp=agents.SimpleAgent
#strace 
python train_tf_adaptive.py \
        --preproc_obsitems=ALL --preproc_center=1 --preproc_layersep=0 \
        --nep_per_loop=20 --loops=20  \
        --env=$envlabel \
        --agent_label=1corner-ppo32-po-preproc_viz3_nolayers__  \
        --agents=tensorforce::$alg,test::$oppadv,test::agents.MouseAgent,player::arrows  \
	--shuffle_agents \
        --num_items=0 --num_wood=0 --num_rigid=0  --start_ammo=0  --delta_ammo=-1 --num_bonus_powerups=40 --num_bonus_bombs=0 \
	--render

#python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=test::agents.SimpleAgent,tensorforce::$alg,test::$opp,test::$opp  --config=$envlabel
#python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=test::$opp,test::$opp,tensorforce::$alg,test::agents.SimpleAgent  --config=$envlabel
#python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=test::$opp,test::$opp,test::agents.SimpleAgent,tensorforce::$alg  --config=$envlabel
done
