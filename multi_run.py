import sys
import multiport
import multipom

shellcmd=sys.argv[1]

print('[multi_run] shellcmd {} multipom.PROCS_EVAL {}'.format(shellcmd,multipom.PROCS_EVAL))

#server_cmd_format_str = '/bin/bash ./{} EVAL'.format(shellcmd)
server_cmd_format_str = shellcmd

final_cmd_strings = []
for i in range(0,multipom.PROCS_EVAL):
    final_cmd_strings.append(server_cmd_format_str)

print(final_cmd_strings)

# this breaks very cleanly :)
multiport.blocking_multiproc_launch(final_cmd_strings)
