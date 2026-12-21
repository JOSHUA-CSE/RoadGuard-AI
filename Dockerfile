FROM cyberbotics/webots.cloud:R2025a-ubuntu22.04

ARG PROJECT_PATH
RUN mkdir -p $PROJECT_PATH
COPY . $PROJECT_PATH

RUN apt-get update && apt-get install -y --no-install-recommends python3-pip \
    && pip3 install --no-cache-dir -r $PROJECT_PATH/controllers/roadguard_controller/requirements.txt \
    && rm -rf /var/lib/apt/lists/*
