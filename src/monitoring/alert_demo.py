"""Demonstrate the alerting pipeline on the VM (Issue #77).

Two ways, both run inside the API container (same host network):

- `test`: posts a synthetic alert straight to Alertmanager. It checks the
  Alertmanager -> Discord path in about 30 s (group_wait) and is resolved after
  --minutes (a second "RESOLVED" message).
- `errors`: sends invalid /classify requests (answered 422, nothing is predicted
  or logged) for --minutes. With no other traffic the error rate goes to 100%,
  so the real rule ClassifyErrorRateHigh goes pending and, after its 5 min
  pending duration, fires: Prometheus -> Alertmanager -> Discord, end to end.

CLI:
  docker exec flight-delay-inference python -m src.monitoring.alert_demo test
  docker exec flight-delay-inference python -m src.monitoring.alert_demo errors --minutes 8
"""

import argparse
import json
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

DEFAULT_ALERTMANAGER = "http://127.0.0.1:9093"
DEFAULT_API = "http://127.0.0.1:8080"
TEST_ALERT = "AlertPipelineTest"
# A flight without any of the required fields: always a 422 from /classify.
INVALID_BODY = {"instances": [{"not_a_feature": 1}], "mode": "demo"}


def _post(url: str, payload, timeout: float = 10) -> int:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # nosec B310
            return response.status
    except urllib.error.HTTPError as err:
        err.close()
        return err.code


def test_alert(minutes: float, now: datetime | None = None) -> list[dict]:
    """Alertmanager v2 payload of one synthetic alert lasting `minutes`."""
    now = now or datetime.now(timezone.utc)
    return [
        {
            "labels": {
                "alertname": TEST_ALERT,
                "severity": "warning",
                "category": "demo",
            },
            "annotations": {
                "summary": "Teste do envio de alertas (src/monitoring/alert_demo.py)",
                "description": f"Alerta sintético; fica resolvido em {minutes:g} min.",
            },
            "startsAt": now.isoformat(),
            "endsAt": (now + timedelta(minutes=minutes)).isoformat(),
        }
    ]


def send_test_alert(alertmanager: str, minutes: float) -> int:
    status = _post(f"{alertmanager}/api/v2/alerts", test_alert(minutes))
    if status != 200:
        raise SystemExit(f"Alertmanager answered {status} ({alertmanager})")
    print(
        f"Alerta {TEST_ALERT} enviado ao Alertmanager. Deve chegar ao Discord em "
        f"~30 s e ficar resolvido em {minutes:g} min."
    )
    return status


def send_errors(api: str, minutes: float, rate: float, sleep=time.sleep) -> dict:
    """Invalid /classify requests at `rate` per second for `minutes`."""
    counts: dict[int, int] = {}
    total = max(1, int(minutes * 60 * rate))
    for i in range(total):
        status = _post(f"{api}/classify", INVALID_BODY)
        counts[status] = counts.get(status, 0) + 1
        if (i + 1) % max(1, int(60 * rate)) == 0:
            print(f"  {i + 1}/{total} pedidos inválidos enviados: {counts}")
        sleep(1 / rate)
    print(
        f"Concluído: {counts}. A regra ClassifyErrorRateHigh dispara após 5 min "
        "acima de 5% de erros e resolve-se ~5 min depois de parar."
    )
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    test = sub.add_parser("test", help="synthetic alert straight to Alertmanager")
    test.add_argument("--alertmanager", default=DEFAULT_ALERTMANAGER)
    test.add_argument("--minutes", type=float, default=5)
    errors = sub.add_parser("errors", help="invalid /classify requests (real rule)")
    errors.add_argument("--api", default=DEFAULT_API)
    errors.add_argument("--minutes", type=float, default=8)
    errors.add_argument("--rate", type=float, default=1.0, help="requests per second")
    args = parser.parse_args(argv)

    if args.command == "test":
        send_test_alert(args.alertmanager, args.minutes)
    else:
        send_errors(args.api, args.minutes, args.rate)


if __name__ == "__main__":
    main()
