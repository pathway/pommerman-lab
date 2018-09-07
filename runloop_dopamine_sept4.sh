while [ 1 ] ; do 
python train_tf_adaptive.py --preproc_obsitems=BOARD \
--preproc_center_viewsize=4 --preproc_center=1 \
--preproc_layersep=1 --nep_per_loop=30 --loops=30 \
--env=PommeFFACompetitionPO-v0 --agent_label=dopamine_dqn2_v4_powerupeater \
--agents=dopamine::rainbow,test::agents.MouseAgent,test::agents.MouseAgent,test::agents.SimpleAgent  \
--num_items=0 --num_wood=0 --num_rigid=8 --start_ammo=0 \
--delta_ammo=0 --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=1.2  ; 
done

