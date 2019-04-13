
import timeit
import time

t0a=timeit.timeit()
t0b=time.clock()
t0c=time.time()

print( t0a,t0b,t0c )

time.sleep(1.0)

t1a=timeit.timeit()
t1b=time.clock()
t1c=time.time()

print( t1a,t1b,t1c )

print( t1a-t0a,t1b-t0b,t1c-t0c )

# only time.time is right!

