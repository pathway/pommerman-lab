ps auxfww| grep EVAL |  grep -v grep

kill `ps auxfww| grep EVAL | cut -c6-16 | grep -v grep`

ps auxfww| grep EVAL | cut -c6-16 | grep -v grep

