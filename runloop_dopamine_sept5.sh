while [ 1 ] ; do 
python train_tf_adaptive.py  --lr=0.001 --rewards=shaped-001  \
 --nep_per_loop=5 --loops=10 \
 --env=PommeFFACompetitionPO-v0 \
 --agent_label=dopamine_dqn3_v4_shaped3 \
 --agents=dopamine::rainbow,test::agents.MouseAgent,test::agents.MouseAgent,test::agents.SimpleAgent  $@ ;
done

