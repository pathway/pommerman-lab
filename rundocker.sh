#!/usr/bin/env bash
pipenv shell
python -m pommerman.cli.train_with_tensorforce  --agents=agents.DockerAgent::test-docker-agent,test::agents.RandomAgent,test::agents.RandomAgent,test::agents.RandomAgent  --config=PommeFFACompetition-v0
