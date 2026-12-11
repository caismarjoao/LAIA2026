# Checklist para confirmar que funciona

- [ ] `docker compose config` não mostra erros.
- [ ] `docker compose run --rm demo-data` cria `data/processed/bts.parquet` se não tens dados reais (opcional).
- [ ] `docker compose up -d --build mlflow` coloca MLflow em Up/healthy.
- [ ] A interface `http://localhost:5000` abre.
- [ ] `docker volume ls` mostra `flight-delay-mlops_mlflow_data`.
- [ ] `docker compose run --rm training` termina com exit code 0 e imprime a tabela de comparação dos modelos e o melhor modelo registado.
- [ ] O MLflow UI mostra o experiment `flight_delay_training_lookup` (antes `flight_delay_training`) com um run pai e um run por modelo (accuracy/F1) e o modelo `flight-delay-classifier`.
- [ ] `docker compose run --rm training python -m src.models.promote_model 1` (ou versão correta) mostra confirmação.
- [ ] `docker compose up -d inference` coloca inference em Up/healthy.
- [ ] `curl http://127.0.0.1:8000/health` devolve `status: ok` e versão correta.
- [ ] `docker compose run --rm training python -m scripts.smoke_test` termina em `OK`.
- [ ] Após `docker compose down` e `docker compose up -d mlflow`, as experiências continuam no MLflow.

## Se algo falhar

```bash
docker compose ps
docker compose logs --tail=150 mlflow
docker compose logs --tail=150 inference
# Para o job de training, consulta o output do comando compose run.
```

Podes automatizar as verificações dos endpoints e do volume com `bash scripts/check_stack.sh` (Linux/macOS/Git Bash), depois de iniciares a inference.
