while [ 1 ] ; do 
python train_tf_adaptive.py  --lr=0.0001 --rewards=shaped-001  \
 --nep_per_loop=20 --loops=20 \
 --env=PommeFFACompetitionPO-v0 \
 --agent_label=tfppo_v4_shaped4 \
 --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  $@ ;
# --agents=tensorforce::ppo,test::agents.MouseAgent,test::agents.MouseAgent,test::agents.SimpleAgent  $@ ;
done

