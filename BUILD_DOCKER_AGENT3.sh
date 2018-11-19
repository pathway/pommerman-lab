set -x
rm -rf tb_logs
docker build -t pommerman/sbl-agent-20 -f examples/docker-agent/Dockerfile.pomagent3 .
