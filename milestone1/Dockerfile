# Use Python 3.13 slim image as base image
FROM python:3.13-slim

WORKDIR /app

# Install dependencies
# Since it's a container, --no-cache-dir forces reinstallation of packages everytime, which is what we want
COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and data
COPY model/train_item_cf.py model/data/clean_data.csv service/app.py ./

# Create artifacts directory
RUN mkdir -p artifacts

# Train the model at build time (uses clean_data.csv)
RUN python train_item_cf.py --clean clean_data.csv --out artifacts/item_cf_artifacts.pkl.gz

# Expose port 8080
EXPOSE 8080

# Run the application
CMD ["python", "app.py"]
