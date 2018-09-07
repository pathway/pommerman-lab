set -x

while [ 1 ] ; do
sleep 1

python train_tf_adaptive.py \
     --preproc_obsitems=BOARD --preproc_center_viewsize=2 --preproc_center=1 --preproc_layersep=1 --nep_per_loop=20 --loops=100000 \
     --env=PommeFFACompetitionPO-v0 --agent_label=krldqn1_layers__2 \
     --agents=krl::dqn,test::agents.ArtfulDodgerAgent,test::agents.MouseAgent,test::agents.SimpleAgent  --shuffle_agents=False \
      --num_items=0 --num_wood=0 --num_rigid=0 --start_ammo=0 --delta_ammo=-1 --num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=2  \
    --render

   # --agents=tensorforce::ppo,test::agents.MouseAgent,test::agents.MouseAgent,test::agents.MouseAgent --shuffle_agents=True \

done

