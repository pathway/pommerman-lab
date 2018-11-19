import sys
import multiport
import multipom

baseport=int(sys.argv[1])
agent_folder=sys.argv[2]
futron = bool(int(sys.argv[3]))

print('[agent_serve_multi] Agent {} Baseport {}  Futron {} multipom.PROCS_AGENT {}'.format(agent_folder,baseport, futron, multipom.PROCS_AGENT,))

server_cmd_format_str = 'CUDA_VISIBLE_DEVICES="" python -m pommerman.agent_serve {port} {agent} {futron_flag}'

final_cmd_strings = []
for port in range(baseport, baseport + multipom.PROCS_AGENT):
    final_cmd_strings.append(server_cmd_format_str.format(port=port,agent=agent_folder,futron_flag="1"))

print(final_cmd_strings)

# this breaks very cleanly :)
multiport.blocking_multiproc_launch(final_cmd_strings)
