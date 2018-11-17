#rew=std
rew=murder-std # TODO: make reward a multi-tuple with ratios
#rew=murder
#rew=murder-shaped
#rew=survival-time
#rew=pu-eater-anxious

ag=runloop_oct12_carebear10 # TODO: actual name for agent folder..?
#ags="sbl::ppo+carebear1000+agent-sbl,test::agents.StimpyAgent,sbl::ppo+carebear1000+agent-sbl,test::agents.SimpleAgent"
ags="sbl::ppo+carebear1000+agent-sbl,test::agents.StimpyAgent,test::agents.SimpleAgent,test::agents.StimpyAgent"

# TODO: preproc includes memtron?
pp="--preproc_obsitems=ALL --preproc_center_viewsize=4 --preproc_center=0 --preproc_layersep=1"

# TODO: remove --start_ammo, --delta_ammo ?
conf1="--num_rigid=36 --num_wood=36 --num_items=20 --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=0.0 --start_ammo=1 --delta_ammo=1 "
strt1="--agent_layout=corner_shuffle --agent_breath=True --agent_passage=True "

conf2="--num_rigid=36 --num_wood=0 --num_items=0 --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=0.0 --start_ammo=1 --delta_ammo=1 "
strt2="--agent_layout=corner_shuffle --agent_breath=True --agent_passage=False "

# TODO: start with FFA
compet="PommeTeamCompetition-v0"

#lp=" --nep_per_loop=3 --loops=5 "
#python train_tf_adaptive.py  --lr=0.01 --rewards=$rew  $lp  --env=PommeFFACompetitionPO-v0  --agent_label=$ag  --agents=$ags  $strt $pp  $conf $@ 

while [ 1 ] ; do 

# TODO: test short loop to debug agent save/load

lp=" --nep_per_loop=1000 --loops=100 "

#echo "-- STANDARD BOARD (blast through) --- "
#python train_tf_adaptive.py  --lr=0.0004 --rewards=$rew  $lp  --env=$compet  --agent_label=$ag  --agents=$ags  $strt1 $pp  $conf1 $@ 

echo "-- NO-WOOD BOARD (faster aggression) --- "
python train_tf_adaptive.py  --lr=0.0004 --rewards=$rew  $lp  --env=$compet  --agent_label=$ag  --agents=$ags  $strt2 $pp  $conf2 $@ 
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
