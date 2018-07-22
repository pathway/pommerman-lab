#python -m pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  --config=PommeFFACompetition-v0
python -m pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.RandomAgent,test::agents.RandomAgent,test::agents.RandomAgent  --config=PommeFFACompetition-v0
