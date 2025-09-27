# Movie Recommendation Service

The movie recommendation service provides movie suggestions based on user preferences.

<WIP\> Currently, it offers an empty list of movies. Once the model is ready, it will integrate with it to provide better recommendations.

The service by default runs on port 8080.

## Requirements
- Docker
- Python 3.13+. If you only use Docker, the runtime is already provided through `Dockerfile`.

## Run the Service
### Using Docker
#### Windows
```
cd milestone1\service
.\run.bat
```
To stop the service, use `.\stop.bat`.
#### Linux/Mac
```
cd milestone1/service
./run.sh
```
To stop the service, use `./stop.sh`.

### Without Docker
```
cd milestone1/service
pip install -r requirements.txt
python app.py
```