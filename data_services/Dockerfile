# Use Python 3.13 slim image as base image
FROM python:3.13-slim

WORKDIR /data_services
COPY ./ ./

# Install dependencies
# Since it's a container, --no-cache-dir forces reinstallation of packages everytime, which is what we want
RUN pip install --no-cache-dir -r requirements.txt

# Set Python to unbuffered mode so logs show up immediately in Docker
ENV PYTHONUNBUFFERED=1

# Run the automated data pipeline
# Use 5 minute (300s) batch interval for reasonable processing chunks
CMD ["python", "automated_data_pipeline.py", "--batch-interval", "300"]

