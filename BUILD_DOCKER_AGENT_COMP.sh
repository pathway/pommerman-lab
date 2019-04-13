set -x
rm -rf tb_logs
docker build -t pommitron/sbl-agent-006 -f examples/docker-agent/Dockerfile.composite.003 .
