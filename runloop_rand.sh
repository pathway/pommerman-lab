set -x

alg=ppo
#envlabel=PommeFFACompetitionPO-v0
envlabel=PommeFFACompetition-v0

opp=agents.RandomAgent

while [ 1 ] ; do
sleep 1
opp=agents.RandomAgent
#opp=agents.SimpleAgent
python train_tf_adaptive.py  --agents=tensorforce::$alg,test::$opp,test::$opp,test::$opp  --config=$envlabel
done

