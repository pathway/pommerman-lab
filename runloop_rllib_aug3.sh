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
python train_rllib_gen.py --preproc_obsitems=ALL --preproc_center=1 --preproc_layersep=0 --nep_per_loop=20 --loops=20  --agent_label=1corner-ppo32-po-preproc_viz3_nolayers__  --agents=tensorforce::$alg,test::$oppadv,test::$opp,test::$opp  --env=$envlabel --rllibconfig='{"num_workers":6}'
#python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=test::agents.SimpleAgent,tensorforce::$alg,test::$opp,test::$opp  --config=$envlabel
#python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=test::$opp,test::$opp,tensorforce::$alg,test::agents.SimpleAgent  --config=$envlabel
#python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=test::$opp,test::$opp,test::agents.SimpleAgent,tensorforce::$alg  --config=$envlabel
done
