@echo off
REM Stop and remove containers and networks.
docker-compose down

REM Remove the built images
docker rmi milestone2-v1
docker rmi milestone2-v2

REM Remove the proxy
docker rmi nginx
docker rmi prom/prometheus
docker rmi grafana/grafana
