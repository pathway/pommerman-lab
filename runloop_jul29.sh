set -x

alg=ppo
#envlabel=PommeFFACompetitionPO-v0
envlabel=PommeFFACompetition-v0

opp=agents.RandomAgent
#python train_tf_adaptive.py  --agents=tensorforce::$alg,test::$opp,test::$opp,test::$opp  --config=$envlabel

while [ 1 ] ; do
sleep 1
opp=agents.RandomAgent
#opp=agents.SimpleAgent
python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=tensorforce::$alg,test::agents.SimpleAgent,test::$opp,test::$opp  --config=$envlabel
#python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=test::agents.SimpleAgent,tensorforce::$alg,test::$opp,test::$opp  --config=$envlabel
#python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=test::$opp,test::$opp,tensorforce::$alg,test::agents.SimpleAgent  --config=$envlabel
#python train_tf_adaptive.py --nep_per_loop=50 --loops=10  --agents=test::$opp,test::$opp,test::agents.SimpleAgent,tensorforce::$alg  --config=$envlabel
done
