# Use Python 3.13 slim image as base image
FROM python:3.13-slim

WORKDIR /model

# Copy model directory
COPY model/ ./
# Copy data_services for S3 operations  
COPY data_services/ /data_services/

# Install dependencies
# Since it's a container, --no-cache-dir forces reinstallation of packages everytime, which is what we want
RUN pip install --no-cache-dir -r requirements.txt
RUN ltt install torch

# Train with default parameters. The command will exit when training is complete.
CMD ["python", "train_models.py"]
