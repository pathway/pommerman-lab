from pommerman import obs_transformer
from pommerman import memtron
import pommerman

import sys

#port = 7111
port = int(sys.argv[1])
agent_folder = sys.argv[2]
futron = bool(int(sys.argv[3]))
print('[agent_serve] Agent {} Port {} Futron {}'.format(agent_folder,port,futron))

print("Agent server port ",port)
pommerman.agents.composite_agent.agent_server(agent_folder, port, futron)

