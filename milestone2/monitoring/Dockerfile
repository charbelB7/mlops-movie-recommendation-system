# Use Python 3.13 slim image as base image
FROM python:3.13-slim

WORKDIR /monitoring
COPY ./ ./

# Install dependencies
# Since it's a container, --no-cache-dir forces reinstallation of packages everytime, which is what we want
RUN pip install --no-cache-dir -r requirements.txt

# Expose port 8081
EXPOSE 8081

# Run the application
CMD ["python", "kafka_monitor.py", "--export-interval", "300"]
