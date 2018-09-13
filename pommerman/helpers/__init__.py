import os

from .. import agents


use_game_servers = os.getenv("PLAYGROUND_USE_GAME_SERVERS")
game_servers = {id_: os.getenv("PLAYGROUND_GAME_INSTANCE_%d" % id_)
                for id_ in range(4)}


# NOTE: This routine is meant for internal usage.
def make_agent_from_string(agent_string, agent_id, docker_env_dict=None):
    agent_type, agent_control = agent_string.split("::")

    assert agent_type in ["comp", "player", "random", "docker", "test", "tensorforce","krl","baselines","dopamine"]

    agent_instance = None

    if agent_type == "player":
        agent_instance = agents.PlayerAgentBlocking(agent_control=agent_control)
    elif agent_type == "comp":
        agent_instance = agents.CompositeAgent()
    elif agent_type == "mouse":
        agent_instance = agents.MouseAgent()
    elif agent_type == "zombie":
        agent_instance = agents.ZombieAgent()
    elif agent_type == "random":
        agent_instance = agents.RandomAgent()
    elif agent_type == "docker":
        port = 10080 # This is the port currently exposed in Dockerfile
        if not use_game_servers:
            server = 'http://localhost'
        else:
            server = game_servers[agent_id]
        assert port is not None
        agent_instance = agents.DockerAgent(
            agent_control, port=port, server=server, env_vars=docker_env_dict)
    elif agent_type == "test":
        agent_instance = eval(agent_control)()
    elif agent_type == "tensorforce":
        agent_instance = agents.TensorForceAgent(algorithm=agent_control)
    elif agent_type == "krl":
        agent_instance = agents.KerasRLAgent()
    elif agent_type == "dopamine":
        agent_instance = agents.DopamineAgentFactory(algorithm=agent_control)
    elif agent_type == "baselines":
        agent_instance = agents.BaselinesAgent()
    elif agent_type == "artful_dodger":
        agent_instance = agents.ArtfulDodgerAgent()

    return agent_instance

