#!/usr/bin/env bash
# Deploy the current champion model to the inference API (Issue #74).
#
# The API loads the champion alias when it starts, so a promotion (#70) only
# reaches the endpoint after a restart. This script, run on the VM by
# .github/workflows/deploy-model.yml after every training run:
#
#   1. compares the champion in the Model Registry with the version on /health;
#      nothing to do when they match (unless FORCE=true);
#   2. loads the new champion and predicts a small batch in a throwaway
#      container, BEFORE touching the API: a broken model is rolled back with
#      no downtime;
#   3. restarts the API (same image), waits for it to be healthy, checks that it
#      serves the new version and runs the smoke test (deploy/smoke_test.py);
#   4. on failure, moves the champion alias back to the version that was being
#      served, tags the failed version (deploy_failed) and restarts again;
#   5. records every attempt: model-deployments.jsonl and current-model.txt on
#      the VM, deployment tags on the version, the job summary, and Discord.
set -Eeuo pipefail

: "${MLFLOW_TRACKING_USERNAME:?Missing MLflow username}"
: "${MLFLOW_TRACKING_PASSWORD:?Missing MLflow password}"

DEPLOY_DIR="${DEPLOY_DIR:-${HOME}/flight-delay-inference}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8080/health}"
HEALTH_ATTEMPTS="${HEALTH_ATTEMPTS:-90}"
FORCE="${FORCE:-false}"
RUN_URL="${RUN_URL:-}"
SCRIPTS="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_FILE="$DEPLOY_DIR/model-deployments.jsonl"

if [[ ! -f "$DEPLOY_DIR/compose.yml" || ! -f "$DEPLOY_DIR/current-image.txt" ]]; then
    echo "ERROR: no inference deployment in $DEPLOY_DIR (run the CD workflow first)"
    exit 1
fi
IMAGE="$(< "$DEPLOY_DIR/current-image.txt")"
export INFERENCE_IMAGE="$IMAGE"
export COMPOSE_PROJECT_NAME="flight-delay-inference"
COMPOSE=(docker compose -f "$DEPLOY_DIR/compose.yml")

# ---------- helpers ----------

# Model Registry step in a throwaway container of the deployed image, with the
# same lookup store mount and LOOKUP_STORE_PATH as the API (docker-compose.vm.yml),
# so `check` computes the features from other flights as /classify does (#67).
LOOKUP_DIR="${LOOKUP_DIR:-${HOME}/lookup}"
LOOKUP_ARGS=()
if [[ -d "$LOOKUP_DIR" ]]; then
    LOOKUP_ARGS=(-v "$LOOKUP_DIR:/app/lookup:ro" -e LOOKUP_STORE_PATH=/app/lookup/store)
fi

registry() {
    docker run --rm -i --network host \
        -e MLFLOW_TRACKING_URI=http://127.0.0.1:5000 \
        -e MLFLOW_TRACKING_USERNAME -e MLFLOW_TRACKING_PASSWORD \
        "${LOOKUP_ARGS[@]}" \
        "$IMAGE" python - "$@" < "$SCRIPTS/model_registry.py"
}

# Discord message (optional). The URL goes through stdin, not the command line.
notify() {
    [[ -n "${DISCORD_WEBHOOK_URL:-}" ]] || return 0
    local payload
    payload=$(printf '{"username": "Flight Delay Deploy", "content": "%s"}' "$1")
    printf 'url = "%s"\n' "$DISCORD_WEBHOOK_URL" |
        curl --silent --show-error --fail --max-time 10 --config - \
            -H "Content-Type: application/json" --data "$payload" > /dev/null ||
        echo "WARNING: Discord notification failed"
}

# One JSON line per attempt (versions are digits or "none", status a word).
log_attempt() {
    local status="$1" from="$2" to="$3" served="$4"
    printf '{"at": "%s", "status": "%s", "from_version": "%s", "to_version": "%s", "served_version": "%s", "image": "%s", "run": "%s"}\n' \
        "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$status" "$from" "$to" "$served" \
        "$IMAGE" "$RUN_URL" >> "$LOG_FILE"
}

summary() {
    echo "$1"
    if [[ -n "${GITHUB_STEP_SUMMARY:-}" ]]; then
        echo "$1" >> "$GITHUB_STEP_SUMMARY"
    fi
}

# Recreate the API container; it loads the champion alias on startup.
restart_api() {
    if ! docker image inspect "$IMAGE" > /dev/null 2>&1; then
        docker pull "$IMAGE"
    fi
    "${COMPOSE[@]}" up -d --no-build --no-deps --force-recreate inference
}

wait_healthy() {
    local container status
    container=$("${COMPOSE[@]}" ps -q inference)
    [[ -n "$container" ]] || return 1
    for _ in $(seq 1 "$HEALTH_ATTEMPTS"); do
        status=$(docker inspect --format \
            '{{if .State.Health}}{{.State.Health.Status}}{{else}}{{.State.Status}}{{end}}' \
            "$container")
        case "$status" in
            healthy) curl --fail --silent --max-time 5 "$HEALTH_URL" > /dev/null && return 0 ;;
            unhealthy | exited) return 1 ;;
        esac
        sleep 2
    done
    return 1
}

# The restarted API must be healthy, serve `expected` and pass the smoke test.
verify_api() {
    local expected="$1" served
    if ! wait_healthy; then
        echo "ERROR: the API did not become healthy"
        "${COMPOSE[@]}" logs --tail=60 inference || true
        return 1
    fi
    served=$(registry served)
    if [[ "$served" != "$expected" ]]; then
        echo "ERROR: the API serves version $served, expected $expected"
        return 1
    fi
    docker exec -i "$("${COMPOSE[@]}" ps -q inference)" python - \
        --request-id "model-deploy-v$expected" < "$SCRIPTS/smoke_test.py"
}

# ---------- deployment ----------

served=$(registry served)
champion=$(registry champion)
echo "Served: version $served | champion: version $champion"

if [[ "$champion" == "none" ]]; then
    echo "ERROR: no champion in the Model Registry"
    exit 1
fi
if [[ "$served" == "$champion" && "$FORCE" != "true" ]]; then
    summary "Model deployment: version $champion is already served, nothing to do."
    exit 0
fi
# Version to roll back to: the one being served, if it is a different one.
previous="$served"
if [[ "$served" == "$champion" ]]; then
    previous="none"
fi

echo "Checking version $champion before restarting the API..."
if ! registry check "$champion"; then
    if [[ "$previous" != "none" ]]; then
        registry rollback --to "$previous" --failed "$champion" \
            --reason "model failed to load or predict before deployment"
    fi
    log_attempt rejected "$served" "$champion" "$served"
    summary "Model deployment: version $champion FAILED the pre-deployment check; champion back to version $served, the API was not restarted."
    notify "Modelo v$champion falhou a verificação antes do deploy. Champion de volta à v$served; a API não foi reiniciada."
    exit 1
fi

echo "Restarting the API with version $champion..."
restart_api
if verify_api "$champion"; then
    registry record "$champion" "deployed_image=$IMAGE" "deployed_run=$RUN_URL" \
        "deployed_replaced=$served" || echo "WARNING: deployment tags not written"
    printf '%s\n' "$champion" > "$DEPLOY_DIR/current-model.txt"
    log_attempt deployed "$served" "$champion" "$champion"
    summary "Model deployment: version $champion deployed (was $served), health check and smoke test passed."
    notify "Modelo v$champion em produção (antes: v$served). Health check e smoke test OK."
    exit 0
fi

# ---------- automatic rollback ----------

if [[ "$previous" == "none" ]]; then
    log_attempt failed "$served" "$champion" "none"
    summary "Model deployment: version $champion FAILED and there is no previous version to roll back to."
    notify "Deploy do modelo v$champion falhou e não há versão anterior para rollback. A API precisa de atenção."
    exit 1
fi

echo "Rolling back to version $served..."
registry rollback --to "$served" --failed "$champion" \
    --reason "API failed the health check or smoke test after the restart"
restart_api
if verify_api "$served"; then
    printf '%s\n' "$served" > "$DEPLOY_DIR/current-model.txt"
    log_attempt rolled_back "$served" "$champion" "$served"
    summary "Model deployment: version $champion FAILED after the restart; rolled back to version $served (healthy)."
    notify "Deploy do modelo v$champion falhou depois do restart. Rollback automático para a v$served concluído."
else
    log_attempt rollback_failed "$served" "$champion" "none"
    summary "Model deployment: version $champion FAILED and the rollback to version $served also failed."
    notify "Deploy do modelo v$champion falhou e o rollback para a v$served também. A API precisa de atenção."
fi
exit 1
