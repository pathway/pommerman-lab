
#while [ 1 ] ; do 

rew=survival-time
#rew=survival-nonstop-valid

ag=dop_v1_sept8_dop14
ags="dopamine::rainbow,test::agents.MouseAgent,test::agents.MouseAgent,test::agents.SimpleAgent"

lp=" --nep_per_loop=50 --loops=20 "
pp="--preproc_obsitems=BOARD --preproc_center_viewsize=2 --preproc_center=1 --preproc_layersep=1"
conf="--num_rigid=0 --num_wood=0 --num_items=0 --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=1 --start_ammo=-1 --delta_ammo=-1 "
 strt="--agent_layout=random --agent_breath=False --agent_passage=False  "

python train_tf_adaptive.py  --lr=0.0001 --rewards=$rew \
 $lp \
 --env=PommeFFACompetitionPO-v0 \
 --agent_label=$ag \
 --agents=$ags \
 $strt \
 $pp \
 $conf \
  $@ ;




#done

#  --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  \
# --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  \
