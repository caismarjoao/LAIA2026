# Guia da VM e do MLflow

Como entrar na VM, confirmar que o MLflow está a correr, treinar o modelo, ver os resultados no Dashboard e abrir a monitorização (Prometheus e Grafana).

| | |
|---|---|
| **IP da VM** | `10.17.0.220` |
| **Entrar por SSH** | utilizador `admin`, password `<password>` |
| **Dashboard do MLflow** | <http://10.17.0.220:5000>, utilizador `admin`, password `<password>` |

> **É preciso ter a VPN ligada para tudo o que está neste guia.** A VM só é acessível através da VPN. Sem ela, o SSH, o treino e o Dashboard ficam à espera até dar timeout.

> **Nunca coloques as passwords reais neste ficheiro nem em nada que vá para o Git.** Só o `.env` as deve ter, e esse ficheiro já está no `.gitignore`.

## 1. Entrar na VM

Com a VPN ligada, abre um terminal e corre:

```bash
ssh admin@10.17.0.220
```

Na primeira ligação aparece uma pergunta sobre a identidade do servidor: escreve `yes` e carrega em Enter.

Depois escreve a password:

```text
<password>
```

Os caracteres não aparecem enquanto escreves, é normal. Escreve a password e carrega em Enter.

Para sair da VM, corre `exit`.

## 2. Ver se o MLflow está a correr

> **Nota sobre o Docker:** por agora, o MLflow corre na VM como serviço `systemd`, e é isso que as secções 2 e 3 descrevem. Numa fase mais à frente vai passar a correr em Docker. Nessa altura, os comandos `systemctl` e `journalctl` deixam de servir e estas secções têm de ser atualizadas.

Dentro da VM:

```bash
sudo systemctl status mlflow
```

O serviço está bem se aparecer `Active: active (running)`. Carrega em `q` para sair deste ecrã.

Para confirmar que o servidor está mesmo a responder:

```bash
curl -i http://localhost:5000/health
```

Uma resposta `200 OK` ou `401 Unauthorized` significa que o servidor está ligado. O `401` só indica que pede login.

Para ver os últimos registos do serviço:

```bash
sudo journalctl -u mlflow -n 50 --no-pager
```

## 3. Reiniciar o MLflow (se for preciso)

Reinicia apenas se o serviço estiver parado ou se o servidor não responder. Avisa o grupo antes, porque um treino que esteja a decorrer pode falhar.

```bash
sudo systemctl restart mlflow
```

O `sudo` pode pedir a password da VM (`<password>`).

Confirma que voltou a ficar ativo:

```bash
sudo systemctl status mlflow
```

Se continuar a falhar, os registos costumam indicar o motivo:

```bash
sudo journalctl -u mlflow -n 100 --no-pager
```

## 4. Treinar o modelo e enviar os resultados para a VM

O treino corre **no teu computador**. Só as métricas e o modelo é que são enviados para o MLflow na VM.

### 4.1. Preencher o `.env`

Sem o `.env` preenchido, os resultados **não vão para a VM**: o treino tenta usar um servidor local (`http://localhost:5000`).

Na raiz do repositório, copia o exemplo:

```bash
cp .env.example .env
```

Abre o `.env` e deixa-o assim, com a password real no lugar de `<password>`:

```env
MLFLOW_TRACKING_URI=http://10.17.0.220:5000
MLFLOW_TRACKING_USERNAME=admin
MLFLOW_TRACKING_PASSWORD=<password>
DATA_PATH=.\data\processed\bts.parquet
```

### 4.2. Instalar as dependências

Só é preciso da primeira vez, ou quando o `requirements.txt` mudar:

```bash
pip install -r requirements.txt
```

### 4.3. Confirmar que tens os dados

O treino lê o ficheiro `data/processed/bts.parquet`. Se não o tiveres, gera-o a partir dos CSV em `data/raw/bts`:

```bash
python -m src.data.preprocessing_pipeline
```

### 4.4. Correr o treino

Confirma que a VPN está ligada e corre, **na raiz do repositório**:

```bash
python -m src.models.train
```

Logo no início, confirma que a primeira linha mostra o IP da VM:

```text
0. A ligar ao MLflow em http://10.17.0.220:5000...
```

O treino terminou bem quando aparecer:

```text
Sucesso! O teu pipeline está pronto para Produção.
```

## 5. Ver os resultados no Dashboard

1. Liga a VPN.
2. Abre <http://10.17.0.220:5000> no browser.
3. Quando for pedido o login, usa:
   - **Username:** `admin` (tudo em minúsculas)
   - **Password:** `<password>`
4. Em **Experiments**, abre `flight_delay_training_lookup` (modelos com as features de outros voos; os antigos, só com as features do pedido, estão em `flight_delay_training`). Cada treino aparece como um run `multi_model_temporal_split`; expande-o (**+** à esquerda do nome) para ver um run por modelo (`stage=selection`) e o run `refit_<modelo>` (`stage=refit`). Abre `comparison/models.csv` no run pai para a tabela de comparação. Cada modelo tem sempre a mesma cor (tag `mlflow.runColor`): HGB azul, Random Forest verde, Regressão Logística laranja, baseline cinzento e run pai roxo; o refit tem a cor do seu modelo.
5. Em **Models**, abre `flight-delay-classifier` para ver as versões registadas do modelo (ver secção 5.1).

### 5.1. Model Registry: versões, aliases e tags

Cada treino (`python -m src.models.train_model`, também corrido pelo workflow **Train** em cada push para a `main`) faz:

1. **Seleção:** treina os modelos de `configs/models.yaml` (ou só os de `TRAIN_MODELS`), com as features do pedido e as 13 features de outros voos (#54, #55; `TRAIN_FEATURE_GROUPS`), numa amostra `TRAIN_FRACTION` do período de treino (< 2023-07-01) e avalia-os no teste (>= 2023-07-01). Ganha o melhor `test_f1_macro`; em empate técnico (diferença <= 0.005) ganha o mais leve.
2. **Retreino:** o vencedor é treinado de novo, com os mesmos hiperparâmetros, em **todos os dados** (treino + teste, amostra `REFIT_FRACTION`), para o modelo em produção conhecer também os meses mais recentes. Este modelo já viu o teste, por isso não tem métricas de teste próprias: usa as do run de seleção. O retreino só corre se o quality gate promover o candidato; se o rejeitar, é saltado e regista-se o modelo de seleção (tag `refit=skipped_rejected`), para não gastar memória num modelo que não vai para produção.
3. **Registo:** o modelo retreinado é registado como uma nova versão de `flight-delay-classifier`.

Em cada treino é também avaliado, no mesmo teste, o **baseline "sempre `on_time`"** (run `baseline_always_on_time`, `stage=baseline`). Serve só de referência: aparece na `comparison/models.csv` com `selected=False`, mas nunca é escolhido nem registado. Prevê sempre a classe maioritária, por isso tem accuracy alta (~70%) mas macro-F1 baixo (~0.29); um modelo só acrescenta valor se o superar.

**Métrica principal:** o macro-F1 (`test_f1_macro`), a métrica do leaderboard, é usado na seleção, na promoção a `champion` e na monitorização. Dá o mesmo peso às três classes, por isso só sobe se o modelo detetar de facto os atrasos.

**Nome e versões.** Há um único modelo registado, `flight-delay-classifier` (variável `MODEL_NAME`). Cada treino cria uma versão nova (1, 2, 3, …), que nunca é alterada nem apagada.

**Aliases** (nomes que apontam para uma versão e mudam de sítio):

| Alias | Aponta para | Quem o muda |
|---|---|---|
| `staging` | A última versão treinada, seja melhor ou não | O treino, sempre |
| `champion` | A versão servida pela API (`MODEL_ALIAS`): é o stage **Production** | O treino, só se a nova versão passar o quality gate (abaixo); ou à mão (rollback) |

Usamos aliases em vez dos stages antigos do MLflow ("Staging"/"Production"), que o MLflow tornou obsoletos; `staging` e `champion` fazem o papel desses dois stages.

**Quality gate (Staging → Production).** No fim de cada treino, o candidato e o champion atual são avaliados **nos mesmos voos** (o período de teste, 2023-07 a 2023-12). As versões registadas foram retreinadas com o teste incluído, por isso a comparação usa o **modelo de seleção** de cada versão (treinado só antes do teste, ligado pela tag `selection_run_id`). O candidato só passa a `champion` se:

1. o macro-F1 subir pelo menos `PROMOTION_MIN_GAIN` (por omissão `0.002`; diferenças menores são ruído), **e**
2. nenhuma companhia ou aeroporto de origem com pelo menos `PROMOTION_SUBGROUP_MIN_FLIGHTS` voos no teste (por omissão `1000`) perder mais de `PROMOTION_MAX_SUBGROUP_DROP` de macro-F1 (por omissão `0.02`).

Se o champion não conseguir prever estes dados (por exemplo, foi treinado com outras features), o gate compara o `test_f1_macro` guardado e regista porquê (`promotion_method=stored_metric_fallback`). A primeira versão é promovida diretamente (`no_champion`).

A decisão fica registada no run pai (`promotion/decision.json` com as regras, as métricas e os motivos; `promotion/subgroups.csv` com o macro-F1 de cada subgrupo para os dois modelos; tag `promotion_decision`) e em tags da versão candidata. Quando há promoção, a versão que deixa de ser champion fica **arquivada** (tags `archived=true`, `archived_at`, `replaced_by`) e continua disponível para rollback.

**Tags de cada versão:**

| Tag | Significado |
|---|---|
| `model_name` | Algoritmo (ex.: `hist_gradient_boosting`) |
| `test_f1_macro`, `test_accuracy`, `test_balanced_accuracy`, `test_f1_weighted` | Métricas de teste do run de seleção |
| `selection_metric` | Métrica usada para escolher e promover (`test_f1_macro`) |
| `baseline_test_f1_macro`, `test_f1_macro_vs_baseline`, `baseline_run_id` | Macro-F1 do baseline "sempre `on_time`" no mesmo teste e ganho do modelo sobre ele |
| `promotion_decision` (`promoted`/`rejected`/`manual`), `promotion_method`, `promotion_reason`, `promotion_vs_version`, `promotion_gain`, `promotion_decided_at` | Resultado do quality gate para esta versão e porquê |
| `archived`, `archived_at`, `replaced_by` | Versão que deixou de ser champion e qual a substituiu |
| `live_macro_f1`, `live_baseline_macro_f1`, `live_macro_f1_vs_baseline`, `live_accuracy`, `live_n_labelled`, `live_labelled_from`, `live_labelled_until`, `live_updated_at` | Desempenho real em produção (tráfego `live` com labels), escritas pelo `performance.py --log-to-mlflow` (secção 6); o `sandbox` usa o prefixo `sandbox_` |
| `selection_run_id` | Run onde essas métricas foram medidas |
| `refit_run_id` | Run que treinou o modelo registado |
| `parent_run_id` | Run pai do treino (tabela de comparação) |
| `git_commit` | Commit do código usado |
| `data_version`, `data_md5` | Versão (MD5) do ficheiro de dados |
| `train_fraction`, `refit_fraction` | Amostras usadas na seleção e no retreino |
| `refit_n_rows`, `refit_date_range` | Número de voos e intervalo de datas do retreino |

**Workflow Train** (`.github/workflows/train.yml`, no runner da VM). Corre o pré-processamento e o `train_model` (seleção, retreino, registo e quality gate) quando:

- há um push para a `main` que mexe em `src/`, `requirements-*.txt`, `docker/Dockerfile.training` ou no próprio workflow;
- alguém o lança à mão (**Actions → Train → Run workflow**);
- chega um pedido `repository_dispatch` do tipo `retrain` (para retreino automático, por exemplo depois de um alerta de drift):

  ```bash
  curl -X POST -H "Authorization: Bearer <token>" -H "Accept: application/vnd.github+json" \
      https://api.github.com/repos/<owner>/<repo>/dispatches -d '{"event_type": "retrain"}'
  ```

No fim, a página do run mostra o resumo: a tabela de comparação (com o baseline), a versão registada e a decisão do gate com os motivos. A seguir corre o workflow **Deploy Model**, que põe o novo `champion` em produção se o gate o promoveu ([secção 5.2](#52-deploy-de-novos-modelos-e-rollback)). Se o gate rejeitou, a API fica como está.

**Variáveis do treino:**

| Variável | Por omissão | Significado |
|---|---|---|
| `TRAIN_FRACTION` | `0.2` | Amostra do período de treino usada na seleção |
| `TRAIN_MODELS` | vazio (= todos) | Modelos a comparar, separados por vírgulas |
| `REFIT_FRACTION` | `1.0` | Amostra de todos os dados usada no retreino do vencedor |
| `TRAIN_FEATURE_GROUPS` | vazio (= todos) | Grupos de features de outros voos usados pelo modelo (`previous_leg`, `origin_delays`, `origin_departures`), separados por vírgulas; `none` = só as features do pedido. A API calcula-as com o lookup store (secção 9) |

> **No workflow:** nos **merges** (push na `main`), o `.github/workflows/train.yml` corre em modo rápido: só o HGB, com `TRAIN_FRACTION=0.1` e `REFIT_FRACTION=0.1`, porque cada merge em `src/` volta a treinar. No **treino manual** (**Actions** → **Train** → **Run workflow**) e no retreino pedido por API (`repository_dispatch`), corre o fluxo completo: os 3 modelos comparados com `TRAIN_FRACTION=0.1` (com as 21 colunas, a 50% a Regressão Logística esgota a memória da VM) e o vencedor retreinado com `REFIT_FRACTION=0.5`. Não uses `REFIT_FRACTION=1.0` na VM: com 13,3M voos o retreino morre sem memória (`exit 137`), porque a matriz pré-processada tem 4 GB em `float64` e o early stopping do HGB copia-a. Em qualquer dos casos, o retreino só corre se o quality gate promover o candidato.

### 5.2. Deploy de novos modelos e rollback

A API só carrega o `champion` quando arranca, por isso uma promoção só chega ao endpoint depois de um restart. O workflow **Deploy Model** ([`.github/workflows/deploy-model.yml`](.github/workflows/deploy-model.yml), script [`deploy/deploy_model.sh`](deploy/deploy_model.sh)) corre na VM no fim de cada treino na `main` e:

1. Compara o `champion` do Model Registry com a versão que a API mostra em `/health`. Se forem iguais, não faz nada.
2. **Antes de tocar na API**, carrega o modelo novo num contentor temporário (mesma imagem) e prevê alguns voos **como o `/classify`**: faz as mesmas verificações de arranque da API (contrato do modelo e lookup store, se o modelo usar features de outros voos) e junta as features do lookup (#67). O contentor monta o mesmo `~/lookup` (ou `$LOOKUP_DIR`) com o mesmo `LOOKUP_STORE_PATH`. Se falhar, o `champion` volta à versão em produção e a API nem é reiniciada (sem indisponibilidade).
3. Reinicia a API com a mesma imagem e confirma três coisas: fica saudável, `/health` mostra a versão nova e o smoke test passa (`deploy/smoke_test.py`).
4. **Rollback automático:** se algum destes passos falhar, o alias `champion` volta à versão anterior, a versão nova fica marcada (`deploy_failed`, `deploy_failed_reason`, `rolled_back_to`) e a API é reiniciada com a versão anterior.
5. Regista cada tentativa:
   - na VM: `~/flight-delay-inference/model-deployments.jsonl` (uma linha por tentativa) e `current-model.txt` (a versão em produção);
   - no Model Registry: tags `deployed_at`, `deployed_image`, `deployed_run` e `deployed_replaced` na versão;
   - no resumo do workflow e no Discord (secret `DISCORD_WEBHOOK_URL`).

O deploy de código (`cd.yml`) usa o mesmo grupo de concorrência, por isso os dois nunca reiniciam a API ao mesmo tempo. Também regista a versão do modelo em `model-deployments.jsonl` (`status: image_deployed`).

**Rollback manual** para uma versão anterior: **Actions** → **Deploy Model** → **Run workflow**, com `model_version` = a versão pretendida. O workflow passa-lhe o alias `champion` (o champion atual fica arquivado e a versão escolhida é desarquivada) e faz o deploy com as mesmas verificações. Para voltar a uma imagem anterior (código), corre o **CD - Inference Docker** com `image_ref` igual ao conteúdo de `previous-image.txt`.

Na VM, para ver o histórico:

```bash
cat ~/flight-delay-inference/current-model.txt
tail -n 5 ~/flight-delay-inference/model-deployments.jsonl
```

## 6. Consultar o registo de pedidos e predições

A API de inferência guarda cada voo classificado numa base de dados SQLite, para mais tarde a juntar com o ground truth de cada ronda. Cada linha tem o `request_id`, a hora do pedido em UTC (`received_at`), a versão do modelo, a predição, as colunas da chave do voo (`fl_date`, `op_unique_carrier`, `op_carrier_fl_num`, `origin_airport_id`, …) e as features enviadas ao modelo (`features_json`).

| | |
|---|---|
| **Ficheiro no contentor** | `/app/logs/predictions.db` |
| **Volume Docker** | `flight-delay-inference_prediction_logs` |
| **Retenção** | 180 dias (`PREDICTION_LOG_RETENTION_DAYS` em `deploy/docker-compose.vm.yml`; `0` guarda tudo) |

O volume sobrevive aos deploys automáticos. **Nunca corras `docker compose down -v` nem `docker volume rm` neste volume**, porque isso apaga o registo todo.

A retenção tem de ser maior do que o tempo até sair o ground truth de cada ronda. Se for menor, apagam-se predições ainda por avaliar.

A imagem não tem o comando `sqlite3`, por isso as consultas fazem-se com Python dentro do contentor. Dentro da VM:

```bash
docker exec flight-delay-inference python -c "
import sqlite3
c = sqlite3.connect('/app/logs/predictions.db')
print(c.execute('SELECT COUNT(*), MIN(received_at), MAX(received_at) FROM predictions').fetchone())
for row in c.execute('SELECT model_version, prediction, COUNT(*) FROM predictions GROUP BY 1, 2'):
    print(row)
"
```

Os labels que o leaderboard envia para o `POST /labels` ficam na tabela `labels` da mesma base. Para confirmar que estão a chegar e ver a accuracy por `mode` (`sandbox` ou `live`):

```bash
docker exec flight-delay-inference python -c "
import sqlite3
c = sqlite3.connect('/app/logs/predictions.db')
print(c.execute('SELECT mode, COUNT(*), MAX(received_at) FROM labels GROUP BY mode').fetchall())
print(c.execute('''SELECT p.mode, COUNT(*), AVG(p.prediction = l.label)
                   FROM predictions p JOIN labels l USING (request_id, instance_index)
                   GROUP BY p.mode''').fetchall())
"
```

### Relatório de desempenho live (macro-F1)

O `src/monitoring/performance.py` junta predições e labels e calcula o macro-F1 (a métrica do leaderboard), a accuracy e as métricas por classe, sempre comparados com o baseline "sempre `on_time`" calculado nos mesmos voos. Usa só tráfego `live` (o `sandbox` e os pedidos sem `mode` ficam de fora) e abre a base só para leitura, por isso pode correr com a API a funcionar.

```bash
docker exec flight-delay-inference python -m src.monitoring.performance \
    --db /app/logs/predictions.db --out /app/logs/reports
docker cp flight-delay-inference:/app/logs/reports ./reports
```

| Ficheiro | Conteúdo |
|---|---|
| `report.json` | Janela das últimas 24 h que já têm labels (`--window-hours`) e total: nº de predições, cobertura de labels, métricas e baseline |
| `over_time.csv` | Uma linha por dia (`--freq`), para o gráfico do macro-F1 ao longo do tempo |
| `by_model_version.csv` | Métricas por versão do modelo |
| `by_carrier.csv`, `by_origin.csv` | Por companhia e por aeroporto de origem, piores primeiro; só grupos com pelo menos `--min-samples` voos com label (100) |

As labels `live` só chegam no dia seguinte aos voos, por isso a janela termina na última predição que já tem label. Para ver o `sandbox`: `--mode sandbox`.

Para guardar o macro-F1 live no MLflow, junta `--log-to-mlflow`. Cada versão do modelo que serviu tráfego com labels fica com as tags `live_*` (métricas de todas as predições dessa versão com label, e o baseline nos mesmos voos), ao lado do `test_f1_macro` da mesma versão em **Models → flight-delay-classifier**. As tags são substituídas em cada execução; a evolução por dia continua no `over_time.csv`.

```bash
docker exec flight-delay-inference python -m src.monitoring.performance \
    --db /app/logs/predictions.db --out /app/logs/reports --log-to-mlflow
```

Para analisar no teu computador, cria primeiro uma cópia consistente. Não copies só o `predictions.db`: os registos mais recentes podem ainda estar no ficheiro `-wal`.

```bash
docker exec flight-delay-inference python -c "
import sqlite3
sqlite3.connect('/app/logs/predictions.db').backup(sqlite3.connect('/app/logs/export.db'))
"
docker cp flight-delay-inference:/app/logs/export.db ~/predictions_export.db
docker exec flight-delay-inference rm /app/logs/export.db
```

Depois, no teu computador, com a VPN ligada:

```bash
scp admin@10.17.0.220:~/predictions_export.db .
```

E em Python:

```python
import sqlite3
import pandas as pd

df = pd.read_sql("SELECT * FROM predictions", sqlite3.connect("predictions_export.db"))
```

## 7. Drift das features de entrada

O job `src/monitoring/drift_job.py` compara os pedidos `live` registados (por defeito, as últimas 24 h) com a distribuição do treino em `src/monitoring/drift_reference.json`. O tráfego `sandbox` fica de fora. Limiares: PSI > 0,1 `warn` e > 0,25 `alert`; categorias nunca vistas > 5% `warn` e > 15% `alert`; janelas com menos de 500 voos não são avaliadas (`insufficient_data`).

Uma execução (escreve `drift_report.json`, `drift_history.csv` e `drift.prom` em `--out`):

```bash
docker exec flight-delay-inference python -m src.monitoring.drift_job run \
  --db /app/logs/predictions.db --out /app/logs/drift
```

Na VM não é preciso lançar nada à mão: o contentor `flight-delay-monitoring-exporter`, instalado pelo deploy, repete este cálculo de hora a hora, continua a escrever os mesmos ficheiros em `/app/logs/drift` e expõe as métricas `flight_delay_drift_*` ao Prometheus (ver a [secção 8.5](#85-dashboard-de-desempenho-e-drift)). Os alertas estão em [`deploy/monitoring/prometheus/rules/drift.yml`](deploy/monitoring/prometheus/rules/drift.yml) (ver a [secção 8.6](#86-alertas-e-notificações-no-discord)).

O `drift_reference.json` tem de ser regenerado quando o conjunto de treino mudar: `python -m src.monitoring.drift reference`.


## 8. Monitorização: Prometheus e Grafana

O Prometheus recolhe a cada 15 segundos as métricas da API (`/metrics`), e o Grafana mostra-as em dashboards. Os dois correm em Docker na VM, ao lado da API, e são instalados pelo mesmo deploy automático.

| | |
|---|---|
| **Grafana** | <http://10.17.0.220:3000>, utilizador `admin`, password no secret `GRAFANA_ADMIN_PASSWORD` |
| **Dashboard de sistema** | pasta **Flight Delay** → **Flight Delay API - System** (é também a página inicial) |
| **Dashboard do modelo** | pasta **Flight Delay** → **Flight Delay - Model Performance & Drift** ([secção 8.5](#85-dashboard-de-desempenho-e-drift)) |
| **Alertas** | pasta **Flight Delay** → **Flight Delay - Alerts**, e mensagens no Discord ([secção 8.6](#86-alertas-e-notificações-no-discord)) |
| **Prometheus** | só dentro da VM, em `127.0.0.1:9090` (não tem login, por isso não fica exposto) |
| **Alertmanager** | só dentro da VM, em `127.0.0.1:9093` |
| **Configuração** | [`deploy/monitoring/`](deploy/monitoring/): scrape, regras de alerta, Alertmanager, datasources e dashboards em JSON |
| **Volumes Docker** | `flight-delay-inference_prometheus_data` (90 dias ou 5 GB de histórico) e `flight-delay-inference_grafana_data` (utilizadores e definições) |

### 8.1. Primeira instalação: criar o secret

Antes do primeiro deploy com monitorização, cria o secret com a password do Grafana: no GitHub, **Settings** → **Secrets and variables** → **Actions** → **New repository secret**, com o nome `GRAFANA_ADMIN_PASSWORD`.

Enquanto o secret não existir, o deploy instala só a API e mostra o aviso `GRAFANA_ADMIN_PASSWORD secret is not set; monitoring not deployed`.

A password só é aplicada quando o volume do Grafana é criado, no primeiro arranque. Para a mudar mais tarde, usa o Grafana (**Profile** → **Change password**) ou, dentro da VM:

```bash
docker exec flight-delay-grafana grafana cli admin reset-admin-password '<nova password>'
```

### 8.2. Abrir o Grafana

Com a VPN ligada, abre <http://10.17.0.220:3000>.

Se a página não abrir (porto bloqueado na rede do DEI), usa um túnel SSH. No teu computador:

```bash
ssh -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 -L 9093:127.0.0.1:9093 admin@10.17.0.220
```

Enquanto essa sessão estiver aberta, o Grafana fica em <http://localhost:3000> e o Prometheus em <http://localhost:9090>. Em **Status** → **Targets** do Prometheus, o job `inference` deve estar **UP**.

### 8.3. Alterar um dashboard

Os dashboards vêm dos ficheiros JSON do repositório: as alterações feitas no Grafana **não são guardadas**. Para mudar um dashboard:

1. Edita-o no Grafana até ficar como queres.
2. Exporta o JSON: **Share** → **Export** → **Save to file**.
3. Substitui o ficheiro em `deploy/monitoring/grafana/dashboards/` e faz push.

O deploy recria o Prometheus e o Grafana só quando algum ficheiro de `deploy/monitoring/` muda. Os volumes são mantidos, por isso o histórico das métricas não se perde.

### 8.4. Ver o estado dentro da VM

```bash
docker ps --filter name=flight-delay
curl -s http://127.0.0.1:9090/-/ready
curl -s http://127.0.0.1:3000/api/health
docker logs --tail 50 flight-delay-prometheus
docker logs --tail 50 flight-delay-grafana
curl -s http://127.0.0.1:9108/metrics | grep -E 'last_run_success|perf_macro_f1\{'
docker logs --tail 50 flight-delay-monitoring-exporter
curl -s http://127.0.0.1:9093/-/ready
curl -s http://127.0.0.1:9090/api/v1/alerts      # alertas pendentes e ativos
docker logs --tail 50 flight-delay-alertmanager
```

Tal como o volume das predições, **nunca corras `docker compose down -v` nem `docker volume rm`** nestes volumes.

### 8.5. Dashboard de desempenho e drift

O contentor `flight-delay-monitoring-exporter` corre a mesma imagem da API e lê o mesmo registo de predições (`src/monitoring/exporter.py`). Calcula:

- **Desempenho**, a cada 10 minutos, com as labels recebidas em `/labels`: macro-F1, accuracy e a baseline "sempre `on_time`", separados por modo (`live` e `sandbox`). Como as labels chegam no dia seguinte, a "última ronda" são as 24 h de predições até à predição mais recente que já tem label. Os subgrupos (companhia, aeroporto de origem) só aparecem com pelo menos 100 voos com label nessa janela.
- **Drift**, de hora a hora, como na [secção 7](#7-drift-das-features-de-entrada).

As métricas ficam em `127.0.0.1:9108/metrics` (`flight_delay_perf_*` e `flight_delay_drift_*`), e o Prometheus lê-as a cada minuto (job `monitoring-exporter`).

O dashboard **Flight Delay - Model Performance & Drift** tem um seletor **Mode** (`live` por defeito) e estas secções:

| Secção | O que mostra |
|---|---|
| Latest round | Macro-F1, baseline, ganho sobre a baseline, accuracy, voos com label, cobertura de labels e idade da última label |
| Performance over time | Macro-F1 da última ronda ao longo do tempo e uma tabela com uma linha por dia (ronda) |
| Delay categories | F1 por categoria, categorias reais vs previstas e a percentagem de cada categoria prevista ao longo do tempo |
| Subgroups | Mapas de cor da macro-F1 por companhia e pelos 15 piores aeroportos ao longo do tempo, e tabelas por companhia, aeroporto e versão do modelo |
| Input drift | Estado do drift, PSI por feature (agora e ao longo do tempo, com os limiares 0,1 e 0,25), estado por feature e categorias nunca vistas |

Os valores ao longo do tempo vêm do histórico do Prometheus, por isso só existem a partir do momento em que o exportador começou a correr. A tabela por dia é calculada a partir do registo e mostra logo todos os dias com labels (últimos 60).

Para o relatório: escolhe o período no canto superior direito e usa **Share** → **Export** → **PNG**, ou faz uma captura de ecrã do browser.

### 8.6. Alertas e notificações no Discord

O Prometheus avalia as regras de [`deploy/monitoring/prometheus/rules/`](deploy/monitoring/prometheus/rules/) a cada 15 segundos. Os alertas ativos vão para o Alertmanager, que os agrupa e os envia para o canal do Discord.

**Primeira instalação:** cria o secret `DISCORD_WEBHOOK_URL` com o URL do webhook do canal (Discord: **Editar canal** → **Integrações** → **Webhooks**), tal como o da [secção 8.1](#81-primeira-instalação-criar-o-secret). O deploy escreve-o em `~/flight-delay-inference/secrets/discord_webhook_url`, fora do repositório. Sem o secret, os alertas aparecem no Prometheus e no Grafana mas não são enviados. Para trocar de canal, basta atualizar o secret e voltar a correr o deploy.

**Regras:**

| Área | Alerta | Condição | Espera (`for`) | Severidade |
|---|---|---|---|---|
| Sistema | `InferenceApiDown` | o Prometheus não consegue ler a API | 2 min | critical |
| Sistema | `ClassifyServerErrors` | respostas 5xx de `/classify` acima de 1% | 5 min | critical |
| Sistema | `ClassifyErrorRateHigh` | respostas 4xx/5xx de `/classify` acima de 5% | 5 min | warning |
| Sistema | `ClassifyLatencyHigh` | latência p95 de `/classify` acima de 5 s | 10 min | warning |
| Sistema | `LabelDeliveriesFailing` | entregas de `/labels` com 503 nos últimos 15 min | 1 min | warning |
| Desempenho | `LiveMacroF1BelowBaseline` | macro-F1 live da última ronda abaixo da baseline "sempre `on_time`" | 30 min | critical |
| Desempenho | `LiveMacroF1Drop` | macro-F1 live mais de 0,05 abaixo da média dos últimos 7 dias | 1 h | warning |
| Desempenho | `LiveLabelsStale` | nenhuma label live nova há mais de 3 dias | 1 h | warning |
| Subgrupos | `SubgroupDegradationWarn` / `Alert` | degradação local de uma companhia ou aeroporto ≥ 0,10 / ≥ 0,15 (limiares calibrados, [docs/subgroup_monitoring.md](docs/subgroup_monitoring.md)) | 1 h / 15 min | warning / critical |
| Drift | `InputDriftWarn` / `Alert` | PSI > 0,1 / > 0,25, ou categorias novas > 5% / > 15% numa feature | 1 h / 15 min | warning / critical |
| Monitorização | `MonitoringExporterDown`, `PerformanceJobFailing`, `SubgroupJobFailing`, `DriftJobFailing` | o exportador ou um dos seus cálculos falha | 10–30 min | warning |

**Como se evita o excesso de alertas:**

- Todas as regras têm um tempo de espera (`for`): só disparam se a condição se mantiver.
- Os alertas de desempenho só avaliam rondas com pelo menos 500 voos live com label, e os de subgrupos grupos com pelo menos 200.
- O Alertmanager agrupa por alerta e severidade, ou seja, uma mensagem para vários aeroportos ou features. Repete a mensagem de 4 em 4 horas para alertas critical e de 12 em 12 horas para warning, e avisa quando o alerta fica resolvido.
- Um alerta mais grave esconde o menos grave da mesma coisa (por exemplo, `InputDriftAlert` esconde o `InputDriftWarn` da mesma feature). Com a API em baixo, só se recebe `InferenceApiDown`.

**Retreino:** os alertas com o label `action: retrain` são o sinal para retreinar o modelo: `LiveMacroF1BelowBaseline`, `LiveMacroF1Drop`, `SubgroupDegradationAlert` e `InputDriftAlert`.

**Demonstração**, na VM:

```bash
# 1. Só a notificação: alerta de teste diretamente no Alertmanager.
#    Chega ao Discord em cerca de 30 s e fica resolvido ao fim de 5 min.
docker exec flight-delay-inference python -m src.monitoring.alert_demo test

# 2. De ponta a ponta, com uma regra real: 8 min de pedidos inválidos a /classify (422).
#    Nada é previsto nem registado. ClassifyErrorRateHigh fica "pending" no
#    dashboard Alerts, dispara ao fim de 5 min e é resolvido uns minutos depois de o script acabar.
docker exec flight-delay-inference python -m src.monitoring.alert_demo errors --minutes 8
```

Para o relatório, tira screenshots de três sítios: o dashboard **Flight Delay - Alerts** (o alerta "pending" e depois "firing"), a mensagem no Discord e a mensagem "RESOLVED". O Alertmanager pode ser aberto com o túnel SSH (`-L 9093:127.0.0.1:9093`) em <http://localhost:9093>, onde também se pode silenciar um alerta durante uma manutenção.

## 9. Lookup de voos anteriores (#61, #67)

As features que usam outros voos (voo anterior do avião #55, chegadas e partidas recentes na origem #54) são calculadas pela API, em cada `/classify`, a partir do download BTS guardado num *store* de Parquet (`src/inference/lookup.py`). Aplica as **mesmas funções do treino**, com o mesmo `lead_minutes` e as mesmas janelas (ficam no `manifest.json` do store), e só usa resultados conhecidos antes de `CRS_DEP_TIME - lead_minutes`, nunca o do próprio voo. Sem dados na janela, as contagens e `PREV_LEG_STATUS` ficam a 0 e as restantes features ficam em falta, e o pipeline do modelo imputa-as como no treino. Detalhes e prova de que dá os mesmos valores que o treino em 18 000 voos reais: [`docs/features.md`](docs/features.md#inferência-com-o-lookup-issue-67).

A API só abre o store se o modelo servido usar estas features; nesse caso, **sem store não arranca** (o deploy faz rollback). `GET /health` mostra o estado em `lookup` (`null` se o modelo não as usa).

**Tudo automático, sem passos manuais:**

| O quê | Onde | Quem trata |
|---|---|---|
| Download BTS 2024–2026 | `~/data/raw/bts/2024..2026` | copiado uma vez (o download é fixo) |
| Store | `~/lookup/store`, montado em `/app/lookup` só de leitura (`LOOKUP_STORE_PATH=/app/lookup/store`) | passo **Lookup store** do workflow Train: `python -m src.inference.lookup refresh`, só reconstrói se os ficheiros ou os parâmetros mudaram (~1–2 min; senão ~segundos) |
| Regra e parâmetros | `lookup` e `prediction.lead_minutes` em `configs/datasets/bts_flights_config.yaml` | mudar a config dispara o Train, que reconstrói o store |

Monta-se a pasta-mãe (`~/lookup`, ou `$LOOKUP_DIR`) e não o store: uma reconstrução troca `store/` lá dentro com dois `rename`, e um bind mount direto ficaria preso à pasta antiga. A antiga `~/lookup-store` deixou de ser usada e pode ser apagada.

Regra do histórico (`lookup.history`, ou `LOOKUP_HISTORY` no contentor):

| Valor | O que usa |
|---|---|
| `same_day` (em uso) | Os voos antes do corte, no próprio dia e no anterior, como as features do treino. Os voos do leaderboard estão no download; o professor autorizou, na defesa, usar os voos anteriores ao voo a prever (#89) |
| `previous_days` | Só resultados de dias **antes** de `FL_DATE` (as features ficam quase vazias) |

Verificações úteis na VM:

```bash
curl -s http://127.0.0.1:8080/health                     # "lookup": regra e datas do store
cat ~/lookup/store/manifest.json                          # como e quando foi construído
# voos que o leaderboard enviou: estão no download?
docker exec flight-delay-inference python -m src.inference.eval_flights --db /app/logs/predictions.db --store /app/lookup/store
# latência e memória para 1000 voos
docker exec flight-delay-inference python -m src.inference.lookup benchmark --store /app/lookup/store --batch 1000
```

Num PC, o mesmo comando do Train: `python -m src.inference.lookup refresh --raw data/raw/bts --out data/lookup`.

Com o download real (2024-01 a 2026-09: 19,0M voos depois da limpeza, 1004 dias, 240 MB; a construção usa ~1,6 GB), um lote de 1000 voos de dois dias seguidos demora ~160 ms (mediana, p95 ~165 ms, pandas 2.3.3) e o processo chega a ~400 MB. O custo depende do número de **dias** do lote, não do número de voos: um lote espalhado por 25 dias diferentes lê ~1M de linhas e demora ~2,5 s.

## Problemas comuns

| O que acontece | Causa provável | O que fazer |
|---|---|---|
| O SSH, o treino ou o Dashboard ficam à espera até dar timeout | VPN desligada ou MLflow parado | Liga a VPN e segue os passos da [secção 2](#2-ver-se-o-mlflow-está-a-correr) |
| O treino mostra `A ligar ao MLflow em http://localhost:5000` | Falta o `.env` ou o URI não está preenchido | Segue o [passo 4.1](#41-preencher-o-env) |
| Erro `401` ou de autenticação no treino | Credenciais erradas no `.env` | Confirma o `MLFLOW_TRACKING_USERNAME` e o `MLFLOW_TRACKING_PASSWORD` |
| `ModuleNotFoundError: No module named 'src'` | Corrido da pasta errada ou sem `-m` | Corre `python -m src.models.train` na raiz do repositório |
| `FileNotFoundError` em `bts.parquet` | Faltam os dados processados | Segue o [passo 4.3](#43-confirmar-que-tens-os-dados) |
| O Grafana não abre em `:3000` | Monitorização não instalada (falta o secret) ou porto bloqueado | Vê o [passo 8.1](#81-primeira-instalação-criar-o-secret) ou usa o túnel SSH do [passo 8.2](#82-abrir-o-grafana) |
| Painéis do Grafana sem dados | O Prometheus não consegue ler a API | Em **Status** → **Targets** do Prometheus, o job `inference` tem de estar **UP**; confirma `curl http://127.0.0.1:8080/metrics` na VM |
| O deploy falha com `SMOKE TEST FAILED` | A nova imagem responde ao `/health`, mas o `/classify` falha ou devolve um formato errado (o contentor novo fica a correr) | Vê o log do passo **Deploy Inference to VM**. A imagem não foi registada, por isso `~/flight-delay-inference/current-image.txt` ainda tem a última que passou: volta a ela em **Actions** → **CD - Inference Docker** → **Run workflow**, com esse `image_ref` |
| Dashboard do modelo vazio | Ainda não há labels para o modo escolhido, ou o exportador está parado | No dashboard, vê **Performance job** e **Exporter**; na VM, `docker logs --tail 50 flight-delay-monitoring-exporter` |
| Os alertas não chegam ao Discord | Falta o secret `DISCORD_WEBHOOK_URL`, ou o webhook foi apagado | No dashboard **Alerts**, vê **Alertmanager** e **Discord failures**; na VM, `docker logs --tail 50 flight-delay-alertmanager`; testa com `alert_demo test` |
