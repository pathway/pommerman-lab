'''This is the basic docker agent runner'''
import abc
import logging
import json
from flask import Flask, jsonify, request

DEBUG_LOG=False

if DEBUG_LOG:
    LOGGER = logging.getLogger('docker')
    LOGGER.setLevel(logging.INFO)
    handler = logging.FileHandler('/var/log/docker_agent.log')
    handler.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)


class DockerAgentRunner(metaclass=abc.ABCMeta):
    """Abstract base class to implement Docker-based agent"""

    def __init__(self):
        pass

    @abc.abstractmethod
    def act(self, observation, action_space):
        """Given an observation, returns the action the agent should"""
        print('NotImplementedError')
        raise NotImplementedError()

    def run(self, host="0.0.0.0", port=10080):
        """Runs the agent by creating a webserver that handles action requests."""
        app = Flask(self.__class__.__name__)

        @app.route("/action", methods=["POST","GET"])
        def action(): #pylint: disable=W0612
            '''handles an action over http'''
            if DEBUG_LOG: LOGGER.info('DockerAgentRunner.action')

            data = request.get_json()

            observation = data.get("obs")
            observation = json.loads(observation)
            action_space = data.get("action_space")
            action_space = json.loads(action_space)

            #print('obs',observation)
            action = self.act(observation, action_space)
            #print('action',action)
            return jsonify({"action": action})

        @app.route("/ping", methods=["GET"])
        def ping(): #pylint: disable=W0612
            '''Basic agent health check'''
            if DEBUG_LOG: LOGGER.info('DockerAgentRunner.ping')
            return jsonify(success=True)

        if DEBUG_LOG: LOGGER.info("Starting agent server on port %d", port)
        #print(host,port)
        app.run(host=host, port=port)
