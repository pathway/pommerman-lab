
while [ 1 ] ; do
python -m  pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.CompositeAgent,test::agents.CompositeAgent,test::agents.CompositeAgent  --config=PommeFFACompetition-v0 --nep_per_loop 10 --loops 200 --composite_agent_ratio=0.00
python -m  pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.CompositeAgent,test::agents.CompositeAgent,test::agents.CompositeAgent  --config=PommeFFACompetition-v0 --nep_per_loop 10 --loops 200 --composite_agent_ratio=0.50
python -m  pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.CompositeAgent,test::agents.CompositeAgent,test::agents.CompositeAgent  --config=PommeFFACompetition-v0 --nep_per_loop 10 --loops 200 --composite_agent_ratio=0.70
python -m  pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.CompositeAgent,test::agents.CompositeAgent,test::agents.CompositeAgent  --config=PommeFFACompetition-v0 --nep_per_loop 10 --loops 200 --composite_agent_ratio=0.90
python -m  pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.CompositeAgent,test::agents.CompositeAgent,test::agents.CompositeAgent  --config=PommeFFACompetition-v0 --nep_per_loop 10 --loops 200 --composite_agent_ratio=1.0
sleep 1
done

#python -m  pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.CompositeAgent,test::agents.CompositeAgent,test::agents.CompositeAgent  --config=PommeFFACompetition-v0 --nep_per_loop 10 --loops 50 --composite_agent_ratio=0.50

#python -m  pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.CompositeAgent,test::agents.CompositeAgent,test::agents.CompositeAgent  --config=PommeFFACompetition-v0 --nep_per_loop 10 --loops 100 --composite_agent_ratio=0.65

#python -m  pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.CompositeAgent,test::agents.CompositeAgent,test::agents.CompositeAgent  --config=PommeFFACompetition-v0 --nep_per_loop 10 --loops 100 --composite_agent_ratio=0.75


#while [ 1 ] ; do
#  python -m  pommerman.cli.train_with_tensorforce  --agents=tensorforce::ppo,test::agents.CompositeAgent,test::agents.CompositeAgent,test::agents.CompositeAgent  --config=PommeFFACompetition-v0 --nep_per_loop 100 --loops 20 --composite_agent_ratio=0.801
#  sleep 0.5
#done

