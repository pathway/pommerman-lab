import multipom
import multiport

# dont need to be args, because we always use these ports
baseport=multipom.PORT_FUTRON
process_count=multipom.PROCS_FUTRON
server_cmd_format_str = 'CUDA_VISIBLE_DEVICES="" python -m pommerman.futron_serve {port}'

final_cmd_strings = []
for port in range(baseport, baseport + process_count):
    final_cmd_strings.append(server_cmd_format_str.format(port=port))

print(final_cmd_strings)

# this breaks very cleanly :)
multiport.blocking_multiproc_launch(final_cmd_strings)
