while [ 1 ] ; do 
python train_tf_adaptive.py  --lr=0.0001 --rewards=survival-time \
 --nep_per_loop=20 --loops=20 \
 --env=PommeFFACompetitionPO-v0 \
 --agent_label=tfppo_v4_shaped4_sept8 \
 --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  \
 --preproc_obsitems=BOARD --preproc_center_viewsize=2 --preproc_center=1 --preproc_layersep=1  \
 --num_rigid=2 --num_wood=10 --num_items=4 --num_bonus_powerups=10 --num_bonus_bombs=0 --num_bomb_drops=1.2 \
  $@ ;
# --agents=tensorforce::ppo,test::agents.MouseAgent,test::agents.MouseAgent,test::agents.SimpleAgent  $@ ;
done

