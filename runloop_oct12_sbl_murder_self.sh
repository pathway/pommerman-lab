#rew=std
rew=murder-std
#rew=murder
#rew=murder-shaped
#rew=survival-time
#rew=pu-eater-anxious

ag=runloop_oct12_carebear10
ags="sbl::ppo+carebear31_self+agent-sbl,sbl::ppo+carebear30_static+agent-sbl,sbl::ppo+carebear30_static+agent-sbl,test::agents.StimpyAgent"
pp="--preproc_obsitems=ALL --preproc_center_viewsize=4 --preproc_center=1 --preproc_layersep=1"

conf1="--num_rigid=36 --num_wood=36 --num_items=20 --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=0.0 --start_ammo=1 --delta_ammo=1 "
strt1="--agent_layout=corner_shuffle --agent_breath=True --agent_passage=True "

conf2="--num_rigid=36 --num_wood=0 --num_items=0 --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=0.0 --start_ammo=1 --delta_ammo=1 "
strt2="--agent_layout=corner_shuffle --agent_breath=True --agent_passage=False "

#conf="--num_rigid=12 --num_wood=12 --num_items=0 --num_bonus_powerups=10 --num_bonus_bombs=0 --num_bomb_drops=0.0 --start_ammo=10 --delta_ammo=1 "
# strt="--agent_layout=random --agent_breath=False --agent_passage=False  "
#lp=" --nep_per_loop=3 --loops=5 "
#python train_tf_adaptive.py  --lr=0.01 --rewards=$rew  $lp  --env=PommeFFACompetitionPO-v0  --agent_label=$ag  --agents=$ags  $strt $pp  $conf $@ 

while [ 1 ] ; do 

# TODO: test short loop to debug agent save/load

lp=" --nep_per_loop=100 --loops=100 "

echo "-- STANDARD BOARD (blast through) --- "
python train_tf_adaptive.py  --lr=0.0007 --rewards=$rew  $lp  --env=PommeFFACompetitionFastPO-v0  --agent_label=$ag  --agents=$ags  $strt $pp  $conf1 $@ 

echo "-- NO-WOOD BOARD (faster aggression) --- "
python train_tf_adaptive.py  --lr=0.0007 --rewards=$rew  $lp  --env=PommeFFACompetitionFastPO-v0  --agent_label=$ag  --agents=$ags  $strt $pp  $conf2 $@ 
sleep 1

done

#lp=" --nep_per_loop=10 --loops=10 "
#python train_tf_adaptive.py  --lr=0.000001 --rewards=$rew  $lp  --env=PommeFFACompetitionPO-v0  --agent_label=$ag  --agents=$ags  $strt $pp  $conf $@ 


#while [ 1 ] ; do 
#lp=" --nep_per_loop=5 --loops=10 "
#python train_tf_adaptive.py  --lr=0.01 --rewards=$rew  $lp  --env=PommeFFACompetitionPO-v0  --agent_label=$ag  --agents=$ags  $strt $pp  $conf $@ 
#sleep 1
#done

#  --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  \
# --agents=tensorforce::ppo,test::agents.SimpleAgent,test::agents.SimpleAgent,test::agents.SimpleAgent  \
