
while [ 1 ] ; do 

#rew=std
rew=wood-burner
#rew=survival-time
#rew=pu-eater-anxious

ag=runloop_sept16_dop_woodburner
#ags="dopamine::dqn,test::agents.ZombieAgent,test::agents.ZombieAgent,test::agents.SimpleAgent"
ags="dopamine::rickroller,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent"

lp=" --nep_per_loop=25 --loops=5 "
pp="--preproc_obsitems=ALL --preproc_center_viewsize=3 --preproc_center=1 --preproc_layersep=1"
conf="--num_rigid=12 --num_wood=20 --num_items=0 --num_bonus_powerups=10 --num_bonus_bombs=0 --num_bomb_drops=0.0 --start_ammo=10 --delta_ammo=1 "
 strt="--agent_layout=random --agent_breath=False --agent_passage=False  "

python train_tf_adaptive.py  --lr=0.0001 --rewards=$rew \
 $lp \
 --env=PommeFFACompetitionPO-v0 \
 --agent_label=$ag \
 --agents=$ags \
 $strt \
 $pp \
 $conf \
  $@ 


sleep 1

done

#  --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  \
# --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  \
