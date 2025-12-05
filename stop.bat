@echo off
REM Stop and remove containers and networks.
docker-compose down

REM Remove the built images
docker rmi team-7-service_a
docker rmi team-7-service_b
docker rmi team-7-kafka_monitor
docker rmi team-7-data_pipeline
REM Remove the proxy
docker rmi nginx
docker rmi prom/prometheus
docker rmi grafana/grafana
