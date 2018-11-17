import os
import time
import sys

file=sys.argv[1]
mins=sys.argv[2]

file_mod_time = os.stat(file).st_mtime

# Time in seconds since epoch for time, in which logfile can be unmodified.
should_time = time.time() - (30 * 60)

# Time in minutes since last modification of file
last_time = (time.time() - file_mod_time) / 60

print('last_time',last_time)
if last_time < 20:
    print("Newish file")
    sys.exit(0)
else:
    print("Oldish file")
    sys.exit(1)
