ps auxfww| grep TRAIN |  grep -v grep

kill `ps auxfww| grep TRAIN | cut -c6-16 | grep -v grep`

ps auxfww| grep TRAIN | cut -c6-16 | grep -v grep

