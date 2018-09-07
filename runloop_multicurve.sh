
for i in {0..22}; do

python train_tf_adaptive.py \
  --preproc_obsitems=BOARD --preproc_center_viewsize=2 --preproc_center=1 \
  --preproc_center_viewsize=1 --preproc_layersep=1 \
  --nep_per_loop=20 --loops=200 --env=PommeFFACompetitionPO-v0 \
  --agent_label=krldqn2__learn$i \
  --agents=krl::dqn,test::agents.MouseAgent,test::agents.MouseAgent,test::agents.SimpleAgent  \
  --num_items=0 --num_wood=0 --num_rigid=0 --start_ammo=000 --delta_ammo=-1 \
  --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=1.2

done

