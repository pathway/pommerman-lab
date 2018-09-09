
while [ 1 ] ; do 

#rew=survival-time
rew=survival-nonstop-valid

ag=dop_v1_sept8_dop30_multireward_2
ags="dopamine::rainbow,test::agents.MouseAgent,test::agents.MouseAgent,test::agents.SimpleAgent"
lp1=" --nep_per_loop=25 --loops=10 "
lp2=" --nep_per_loop=25 --loops=20 "
pp="--preproc_obsitems=BOARD --preproc_center_viewsize=4 --preproc_center=1 --preproc_layersep=1"
conf="--num_rigid=4 --num_wood=4 --num_items=0 --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=1 --start_ammo=-1 --delta_ammo=-1 "
 strt="--agent_layout=random --agent_breath=False --agent_passage=False  "

#python train_tf_adaptive.py  --lr=0.001 --rewards=$rew \
# --env=PommeFFACompetitionPO-v0 --agent_label=$ag --agents=$ags $lp1 $strt $pp $conf  $@ ;

#python train_tf_adaptive.py  --lr=0.0004 --rewards=$rew \
# --env=PommeFFACompetitionPO-v0 --agent_label=$ag --agents=$ags $lp2 $strt $pp $conf  $@ ;

python train_tf_adaptive.py  --lr=0.0001 --rewards=$rew \
 --env=PommeFFACompetitionPO-v0 --agent_label=$ag --agents=$ags $lp2 $strt $pp $conf  $@ ;

python train_tf_adaptive.py  --lr=0.00004 --rewards=$rew \
 --env=PommeFFACompetitionPO-v0 --agent_label=$ag --agents=$ags $lp2 $strt $pp $conf  $@ ;

python train_tf_adaptive.py  --lr=0.00001 --rewards=$rew \
 --env=PommeFFACompetitionPO-v0 --agent_label=$ag --agents=$ags $lp2 $strt $pp $conf  $@ ;




done

#  --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  \
# --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  \
