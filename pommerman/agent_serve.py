from pommerman import obs_transformer
from pommerman import memtron
import pommerman

import sys

port = 7111
#port = int(sys.argv[1])

print("Agent server")
pommerman.agents.composite_agent.agent_server(port)

