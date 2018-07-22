set -x

while [ 1 ] ; do
python -m pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  --config=PommeFFACompetition-v0
sleep 1
done

