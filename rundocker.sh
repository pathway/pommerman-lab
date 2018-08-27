#!/usr/bin/env bash
docker build -t docker-agent .
python -m pommerman.cli.run_battle --agents=test::agents.SimpleAgent,docker::docker-agent,test::agents.SimpleAgent,test::agents.SimpleAgent --config=PommeFFACompetition-v0
