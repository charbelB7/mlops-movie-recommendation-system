@echo off
REM Stop and remove containers and networks.
docker-compose down

REM Remove the built images for v1 and v2 services
docker rmi milestone2-v1
docker rmi milestone2-v2

REM Remove the proxy
docker rmi nginx
