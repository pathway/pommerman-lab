set -x
rm -rf tb_logs
docker build -t pommerman/sbl-agent-02 -f examples/docker-agent/Dockerfile.pomagent .
