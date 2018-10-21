import time
from pommerman import redislib
from pommerman.scoreboard import scoreboard

rq = redislib.redpom_q()

rq.clear('eval')
print( rq.view('eval') )

tot = scoreboard.init()
while True:
    q = rq.deq('eval')
    if not q:
        time.sleep(1)
        continue
    #print(q)
    tot = scoreboard.add( tot, q )
    print(tot)

print( rq.view('eval') )
