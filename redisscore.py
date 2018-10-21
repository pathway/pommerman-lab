import time
from pommerman import redislib
from pommerman.scoreboard import scoreboard

rq = redislib.redpom_q()

tot = scoreboard.init()
while True:
    q = rq.deq('eval')
    if not q:
        time.sleep(0.1)
        continue
    tot = scoreboard.add( tot, q )
    print(tot)
