s=agent_serv
ps auxfww| grep $s |  grep -v grep

kill `ps auxfww| grep $s | cut -c6-16 | grep -v grep`

ps auxfww| grep $s | cut -c6-16 | grep -v grep

