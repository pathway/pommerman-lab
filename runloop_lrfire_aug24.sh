set -x

runnum=$1

# tfcppo__brd_ctr_vs1_sep_e4__$runnum
# board
# center
# viewsize1


while [ 1 ] ; do
python train_tf_adaptive.py   --preproc_obsitems=BOARD --preproc_center_viewsize=2 \
--preproc_center=1  --preproc_layersep=1   \
--nep_per_loop=10 --loops=20 --env=PommeFFACompetitionPO-v0   \
--agent_label=tfcppo__fulshp__brd_ctr_vs2_sep_e4__$runnum   --lr=0.0001 \
--agents=tensorforce::ppo,test::agents.MouseAgent,test::agents.MouseAgent,test::agents.SimpleAgent    \
--num_items=0 --num_wood=4 --num_rigid=4 --start_ammo=1 --delta_ammo=1   \
--num_bonus_powerups=0 --num_bonus_bombs=0 --num_bomb_drops=0 --render
done
