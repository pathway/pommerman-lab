from pommerman import obs_transformer
from pommerman import memtron

import sys

port = int(sys.argv[1])

print("Futron server")
memtron.futron_server(port)


