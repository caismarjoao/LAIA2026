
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

# Prometheus + Grafana (issue #60). Runs only after the API is healthy and
# never fails the deployment: the API is already serving, so a monitoring
# problem is reported as a warning.
wait_for_url() {
    local name="$1" url="$2"
    for _ in $(seq 1 60); do
        if curl --fail --silent --max-time 5 "$url" > /dev/null; then
            echo "OK - $name is up"
            return 0
        fi
        sleep 2
    done
    echo "WARNING: $name did not answer on $url"
    "${COMPOSE[@]}" logs --tail=40 "$name" || true
    return 1
}

deploy_monitoring() {
    if [[ -z "${GRAFANA_ADMIN_PASSWORD:-}" ]]; then
        echo "WARNING: GRAFANA_ADMIN_PASSWORD secret is not set; monitoring not deployed"
        return 0
    fi

    # Configuration folder named after its content: a change gives a new path,
    # so Compose recreates the containers; no change leaves them running.
    local hash staging
    hash=$(
        cd deploy/monitoring &&
            find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum |
            sha256sum | cut -c1-12
    )
    export MONITORING_DIR="$DEPLOY_DIR/monitoring-$hash"

    if [[ ! -d "$MONITORING_DIR" ]]; then
        staging="$MONITORING_DIR.tmp"
        rm -rf -- "$staging"
        cp -r deploy/monitoring "$staging"
        # Grafana and Prometheus do not run as this user: files must be readable.
        chmod -R a+rX "$staging"
        mv -- "$staging" "$MONITORING_DIR"
    fi

    # Alertmanager (issue #77) needs the Discord webhook. The secret is written
    # outside the repository and the configuration folder, so it never changes
    # the configuration hash and is never copied with it.
    local services=(prometheus grafana monitoring-exporter) webhook_changed=false
    export ALERTMANAGER_SECRETS_DIR="$DEPLOY_DIR/secrets"
    if [[ -n "${DISCORD_WEBHOOK_URL:-}" ]]; then
        local webhook_file="$ALERTMANAGER_SECRETS_DIR/discord_webhook_url"
        install -d -m 755 "$ALERTMANAGER_SECRETS_DIR"
        if [[ ! -f "$webhook_file" ]] ||
            [[ "$(cat "$webhook_file")" != "$DISCORD_WEBHOOK_URL" ]]; then
            # Alertmanager runs as "nobody" in its container: the file must be
            # world-readable (the home folder itself is not open to other users).
            (umask 022 && printf '%s' "$DISCORD_WEBHOOK_URL" > "$webhook_file.tmp")
            mv -- "$webhook_file.tmp" "$webhook_file"
            webhook_changed=true
        fi
        services+=(alertmanager)
    else
        echo "WARNING: DISCORD_WEBHOOK_URL secret is not set; alerts are not notified"
    fi

    echo "Deploying monitoring (configuration $hash)..."
    if ! "${COMPOSE[@]}" up -d --no-build "${services[@]}"; then
        echo "WARNING: monitoring containers could not be started"
        return 0
    fi
    # Same mount path with a new webhook: Alertmanager reads it again on restart.
    if [[ "$webhook_changed" == true ]]; then
        "${COMPOSE[@]}" restart alertmanager > /dev/null || true
    fi

    # Keep only the configuration in use.
    find "$DEPLOY_DIR" -maxdepth 1 -type d -name 'monitoring-*' \
        ! -path "$MONITORING_DIR" -exec rm -rf -- {} +

    wait_for_url prometheus http://127.0.0.1:9090/-/ready || true
    wait_for_url grafana http://127.0.0.1:3000/api/health || true
    wait_for_url monitoring-exporter http://127.0.0.1:9108/metrics || true
    if [[ -n "${DISCORD_WEBHOOK_URL:-}" ]]; then
        wait_for_url alertmanager http://127.0.0.1:9093/-/ready || true
    fi
}

# Each deploy pulls a new inference image; without this the old ones fill the
# VM disk. Images used by running containers (API, Prometheus, Grafana) are
# kept, and older inference images stay in GHCR for a rollback. Runs only after
# a successful deploy and never fails it.
cleanup_images() {
    echo "Removing unused Docker images..."
    docker image prune -af || echo "WARNING: could not prune Docker images"
    docker builder prune -af || echo "WARNING: could not prune Docker build cache"
    df -h / || true
}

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

            # Smoke test (#76): a real /classify request to the new container.
            # Runs before the image is recorded, so an image that fails it never
            # becomes current-image.txt. The script is sent from this checkout,
            # so a rollback to an older image is checked too.
            echo "Running smoke test..."
            DIGEST="${IMAGE_REF##*:}"
            if ! docker exec -i "$CONTAINER_ID" python - \
                --request-id "smoke-${DIGEST:0:12}" \
                < deploy/smoke_test.py; then
                echo "ERROR: smoke test failed; the image was not recorded"
                "${COMPOSE[@]}" logs --tail=80 inference
                exit 1
            fi

            # Save successful deployment reference
            if [[ -f "$DEPLOY_DIR/current-image.txt" ]]; then
                cp "$DEPLOY_DIR/current-image.txt" \
                   "$DEPLOY_DIR/previous-image.txt"
            fi

            printf '%s\n' "$IMAGE_REF" \
                > "$DEPLOY_DIR/current-image.txt"

            # Model version now served (#74): same record as deploy_model.sh.
            MODEL_VERSION=$(
                docker exec -i "$CONTAINER_ID" python - served \
                    < deploy/model_registry.py || echo none
            )
            printf '%s\n' "$MODEL_VERSION" > "$DEPLOY_DIR/current-model.txt"
            printf '{"at": "%s", "status": "image_deployed", "served_version": "%s", "image": "%s"}\n' \
                "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$MODEL_VERSION" "$IMAGE_REF" \
                >> "$DEPLOY_DIR/model-deployments.jsonl"

            echo "OK - Inference deployed successfully"
            echo "Image: $IMAGE_REF"
            echo "Model version: $MODEL_VERSION"

            deploy_monitoring || echo "WARNING: monitoring deployment failed"
            cleanup_images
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
