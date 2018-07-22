set -x

alg=ppo
envlabel=PommeFFACompetitionPO-v0

opp=agents.RandomAgent
python -m pommerman.cli.train_with_tensorforce  --agents=tensorforce::$alg,test::$opp,test::$opp,test::$opp  --config=$envlabel

while [ 1 ] ; do
sleep 1
opp=agents.SimpleAgent
python -m pommerman.cli.train_with_tensorforce  --agents=tensorforce::$alg,test::$opp,test::$opp,test::$opp  --config=$envlabel
done

