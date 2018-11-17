''' Helpers'''
import os
from .. import agents

USE_GAME_SERVERS = os.getenv("PLAYGROUND_USE_GAME_SERVERS")
GAME_SERVERS = {id_: os.getenv("PLAYGROUND_GAME_INSTANCE_%d" % id_)
                for id_ in range(4)}



# NOTE: This routine is meant for internal usage.
def make_agent_from_string(agent_string, agent_id, docker_env_dict=None):
    '''Internal helper for building an agent instance'''
    if docker_env_dict: print(docker_env_dict)
    agent_type, agent_control = agent_string.split("::")

    agent_label = None
    agent_icon = None
    if "+" in agent_control: agent_control, agent_label, agent_icon = agent_control.split("+")


    assert agent_type in ["comp", "player", "random", "docker", "test", "tensorforce","krl","baselines","dopamine","sbl","wrap","remote","pommitron"]

    agent_instance = None

    if agent_type == "player":
        agent_instance = agents.PlayerAgentBlocking(agent_control=agent_control)
    elif agent_type == "mouse":
        agent_instance = agents.MouseAgent()
    elif agent_type == "zombie":
        agent_instance = agents.ZombieAgent()
    elif agent_type == "simple":
        agent_instance = agents.SimpleAgent()
    elif agent_type == "random":
        agent_instance = agents.RandomAgent()
    elif agent_type == "pommitron":
        agent_instance = agents.PommitronAgent()
    elif agent_type == "docker":

        #port = agent_id + 1000
        port = int(agent_control)
        #port = 10080 #+ agent_id # This is the port currently exposed in Dockerfile
        if not USE_GAME_SERVERS:
            server = 'http://localhost'
        else:
            server = GAME_SERVERS[agent_id]
        assert port is not None
        agent_instance = agents.DockerAgent(
            agent_control, port=port, server=server, env_vars=docker_env_dict)
    elif agent_type == "http":
        host, port = agent_control.split(":")
        agent_instance = agents.HttpAgent(port=port, host=host)
    elif agent_type == "test":
        agent_instance = eval(agent_control)()
    elif agent_type == "tensorforce":
        agent_instance = agents.TensorForceAgent(algorithm=agent_control)
    #elif agent_type == "krl":
    #    agent_instance = agents.KerasRLAgent()
    #elif agent_type == "dopamine":
    #    agent_instance = agents.DopamineAgentFactory(algorithm=agent_control)
    elif agent_type == "baselines":
        agent_instance = agents.BaselinesAgent()
    elif agent_type == "sbl":
        agent_instance = agents.StableBaselinesAgentFactory(algorithm=agent_control)
    elif agent_type == "remote":
        agent_instance = agents.AgentRemote(port_list_string=agent_control)
    elif agent_type == "wrap":
        agent_instance = agents.NullAgent()
        agent_instance.is_wrap=True
        agent_instance.wrap_index=int(agent_control)

    # all agents
    agent_instance.config_string = agent_string

    if agent_label or agent_icon:
        agent_instance.agent_image = agent_icon

    # labelled agents only
    if agent_label:
        agent_instance.folder = agent_label
        print(agent_instance.folder,agent_instance.agent_image)

    return agent_instance

