
#!/usr/bin/env bash
set -Eeuo pipefail

# Required configuration
: "${IMAGE_REF:?IMAGE_REF is required}"
: "${GHCR_TOKEN:?GHCR_TOKEN is required}"
: "${GITHUB_REPOSITORY:?GITHUB_REPOSITORY is required}"
: "${GITHUB_ACTOR:?GITHUB_ACTOR is required}"
: "${MLFLOW_TRACKING_USERNAME:?Missing MLflow username}"
: "${MLFLOW_TRACKING_PASSWORD:?Missing MLflow password}"

EXPECTED_VM_IP="${EXPECTED_VM_IP:-10.17.0.220}"
EXPECTED_IMAGE="ghcr.io/${GITHUB_REPOSITORY,,}-inference"

# Only allow an immutable image from this repository
if [[ ! "$IMAGE_REF" =~ ^ghcr\.io/[a-z0-9_.-]+/[a-z0-9_.-]+@sha256:[a-f0-9]{64}$ ]] ||
   [[ "${IMAGE_REF%@sha256:*}" != "$EXPECTED_IMAGE" ]]; then
    echo "ERROR: invalid GHCR image reference"
    exit 1
fi

# Ensure the runner is on the correct VM
if ! hostname -I | tr ' ' '\n' | grep -Fxq "$EXPECTED_VM_IP"; then
    echo "ERROR: runner is not on VM $EXPECTED_VM_IP"
    exit 1
fi

# The published image is linux/amd64
if [[ "$(uname -m)" != "x86_64" ]]; then
    echo "ERROR: incompatible VM architecture"
    exit 1
fi

docker info > /dev/null

# Verify MLflow availability
MLFLOW_STATUS=$(
    curl --silent --show-error \
         --output /dev/null \
         --write-out '%{http_code}' \
         --max-time 5 \
         http://127.0.0.1:5000/health || true
)

if [[ "$MLFLOW_STATUS" != "200" &&
      "$MLFLOW_STATUS" != "401" ]]; then
    echo "ERROR: MLflow is unavailable"
    exit 1
fi

# Persistent deployment configuration
DEPLOY_DIR="${HOME}/flight-delay-inference"
mkdir -p "$DEPLOY_DIR"

install -m 644 \
    deploy/docker-compose.vm.yml \
    "$DEPLOY_DIR/compose.yml"

# Temporary Docker authentication
DOCKER_CONFIG="$(mktemp -d)"
export DOCKER_CONFIG

cleanup() {
    rm -rf -- "$DOCKER_CONFIG"
}
trap cleanup EXIT

echo "Logging in to GHCR..."

printf '%s' "$GHCR_TOKEN" |
    docker login ghcr.io \
        --username "$GITHUB_ACTOR" \
        --password-stdin > /dev/null

echo "Pulling tested inference image..."
docker pull "$IMAGE_REF"

export INFERENCE_IMAGE="$IMAGE_REF"
export COMPOSE_PROJECT_NAME="flight-delay-inference"

COMPOSE=(
    docker compose
    -f "$DEPLOY_DIR/compose.yml"
)

echo "Validating Compose..."
"${COMPOSE[@]}" config --quiet

echo "Deploying inference..."
"${COMPOSE[@]}" up \
    -d \
    --no-build \
    --no-deps \
    --force-recreate \
    inference

CONTAINER_ID=$(
    "${COMPOSE[@]}" ps -q inference
)

if [[ -z "$CONTAINER_ID" ]]; then
    echo "ERROR: container was not created"
    exit 1
fi

echo "Checking inference health..."

for attempt in $(seq 1 90); do

    STATUS=$(
        docker inspect \
            --format '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' \
            "$CONTAINER_ID"
    )

    if [[ "$STATUS" == "healthy" ]]; then

        if curl --fail --silent --max-time 5 \
            http://127.0.0.1:8080/health \
            > /dev/null; then

            # Save successful deployment reference
            if [[ -f "$DEPLOY_DIR/current-image.txt" ]]; then
                cp "$DEPLOY_DIR/current-image.txt" \
                   "$DEPLOY_DIR/previous-image.txt"
            fi

            printf '%s\n' "$IMAGE_REF" \
                > "$DEPLOY_DIR/current-image.txt"

            echo "OK - Inference deployed successfully"
            echo "Image: $IMAGE_REF"
            exit 0
        fi
    fi

    if [[ "$STATUS" == "unhealthy" ||
          "$STATUS" == "exited" ]]; then
        break
    fi

    sleep 2
done

echo "ERROR: inference did not become healthy"

"${COMPOSE[@]}" ps -a
"${COMPOSE[@]}" logs --tail=80 inference

exit 1
