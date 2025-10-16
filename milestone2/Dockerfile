# Use Python 3.13 slim image as base image
FROM python:3.13-slim

WORKDIR /app
COPY service/ ./

# Install dependencies
# Since it's a container, --no-cache-dir forces reinstallation of packages everytime, which is what we want
RUN pip install --no-cache-dir -r requirements.txt

# Expose port 8080
EXPOSE 8080

# Run the application
CMD ["python", "app.py", "--artifact-path", "artifacts/artifacts.pkl.gz"]
