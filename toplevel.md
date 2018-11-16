# agent train/eval
./trainer_kick.sh EVAL
./trainer_kick.sh EVAL
#...

# futron
python futron_serve_multi.py # server
python futron_train.py # trainer


# agent servers
./REMOTE_AGENT_multi-kick.sh
./REMOTE_AGENT_multi-base.sh
./REMOTE_AGENT_multi-start.sh


# immortatron multiproc writer
python multi_eval.py trainer_kick.sh
