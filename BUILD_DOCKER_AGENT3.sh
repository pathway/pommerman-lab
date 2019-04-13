set -x
rm -rf tb_logs
docker build -t pommerman/sbl-agent-30 -f examples/docker-agent/Dockerfile.pomagent3 .
