# Stop and remove containers and networks.
docker-compose down

# Remove the built images for v1 and v2 services
docker rmi milestone2-v1
docker rmi milestone2-v2

# Remove the proxy
docker rmi nginx
docker rmi prom/prometheus
docker rmi grafana/grafana
