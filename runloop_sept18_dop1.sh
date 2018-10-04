
while [ 1 ] ; do 

#rew=std
rew=murder
#rew=survival-time
#rew=pu-eater-anxious

ag=runloop_sept18_dop1
#ags="dopamine::dqn,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent"
ags="dopamine::rickroller,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent"

lp=" --nep_per_loop=25 --loops=10 "
pp="--preproc_obsitems=ALL --preproc_center_viewsize=2 --preproc_center=1 --preproc_layersep=1"
conf="--num_rigid=36 --num_wood=36 --num_items=0 --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=0.0 --start_ammo=1 --delta_ammo=1 "
 strt="--agent_layout=standard --agent_breath=True --agent_passage=True  "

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
