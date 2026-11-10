
#!/usr/bin/env bash

set -euo pipefail

# Required environment variables
: "${IMAGE_REF:?IMAGE_REF is required}"

DEPLOY_DIR="${DEPLOY_DIR:-/opt/flight-delay-mlops}"

# Validate GHCR image reference
if [[ ! "$IMAGE_REF" =~ ^ghcr\.io/[a-z0-9._/-]+@sha256:[a-f0-9]{64}$ ]]; then
    echo "Invalid image reference"
    exit 1
fi

# Go to project directory
cd "$DEPLOY_DIR"

# Check required configuration files
test -f docker-compose.yml
test -f deploy/docker-compose.vm.yml

# Check Docker availability
docker info > /dev/null

# Set image to deploy
export INFERENCE_IMAGE="$IMAGE_REF"

COMPOSE_FILES=(
    -f docker-compose.yml
    -f deploy/docker-compose.vm.yml
)

echo "Downloading Docker image..."

docker pull "$INFERENCE_IMAGE"

echo "Validating Docker Compose configuration..."

docker compose "${COMPOSE_FILES[@]}" config --quiet

echo "Deploying inference container..."

docker compose "${COMPOSE_FILES[@]}" up \
    -d \
    --no-deps \
    --no-build \
    --force-recreate \
    inference

echo "Checking inference health..."

CONTAINER_ID=$(
    docker compose "${COMPOSE_FILES[@]}" ps -q inference
)

test -n "$CONTAINER_ID"

for attempt in $(seq 1 45); do

    STATUS=$(
        docker inspect \
            --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' \
            "$CONTAINER_ID"
    )

    if [[ "$STATUS" == "healthy" || "$STATUS" == "running" ]]; then

        if curl \
            --fail \
            --silent \
            --max-time 5 \
            http://127.0.0.1:8000/health \
            > /dev/null; then

            echo "Inference deployment successful!"
            exit 0
        fi
    fi

    if [[ "$STATUS" == "unhealthy" || "$STATUS" == "exited" ]]; then
        echo "Inference container failed"
        break
    fi

    sleep 3
done

echo "Deployment failed!"

docker compose "${COMPOSE_FILES[@]}" \
    logs --tail=100 inference

exit 1
