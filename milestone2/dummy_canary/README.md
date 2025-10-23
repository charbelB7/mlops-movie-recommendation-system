__NOTE: This is a temporary README file.__

# Canary Rollout Mechanism
The canary rollout mechanism for the movie recommendation service serves to
deploy two versions of the recommendation model.

The service by default runs on port 8080.

## How to run (on Linux)

Run the `run_canary_rollout.sh` script found in the `dummy_canary` folder.
```
cd milestone2/
./run_canary_rollout.sh
```
Stop the service using `stop_canary_rollout.sh` found in the same folder.


## How it works

We’re using Docker Compose to run two versions of our movie recommendation
service — the old model and the canary (new) model — at the same time.

Each version runs inside its own isolated Docker container, and NGINX sits in
front of them as a load balancer, routing a small percentage of traffic to the
canary version.

