# LAIA2026: previsão de atrasos de voos (MLOps)

Projeto de Laboratório de Inteligência Artificial Avançada. O sistema classifica cada voo dos EUA numa de três categorias de atraso na chegada, com um pipeline MLOps completo: dados, treino, registo de modelos, deploy automático, monitorização e alertas.

| Categoria | Atraso na chegada | Classe |
|---|---|---|
| `on_time` | < 15 min | 0 |
| `moderate_delay` | ≥ 15 e < 60 min | 1 |
| `severe_delay` | ≥ 60 min | 2 |

- **Dados:** BTS On-Time Performance (Bureau of Transportation Statistics). O treino usa 2022–2023. Os dados de 2024–2026 servem só de fonte para as features de voos anteriores na inferência, e os testes anti-leakage garantem isso (#68).
- **Métrica principal:** macro-F1. O baseline "prevê sempre `on_time`" tem ~70% de accuracy, mas macro-F1 ~0,29.
- **Endpoint em produção:** `POST http://10.17.0.220:8080/classify`. Precisa da VPN do DEI.

## Índice

1. [Arquitetura](#1-arquitetura)
2. [Estrutura do repositório](#2-estrutura-do-repositório)
3. [Instalação local](#3-instalação-local)
4. [Dados](#4-dados)
5. [Treino](#5-treino)
6. [Usar a API (`/classify`)](#6-usar-a-api-classify)
7. [Deploy](#7-deploy)
8. [Monitorização e alertas](#8-monitorização-e-alertas)
9. [Versionamento dos dados (DVC)](#9-versionamento-dos-dados-dvc)
10. [Qualidade, testes e CI](#10-qualidade-testes-e-ci)
11. [Relatório e documentação](#11-relatório-e-documentação)

## 1. Arquitetura

```mermaid
flowchart LR
    subgraph DEV["Desenvolvimento"]
        Dev["Programador"] -->|pull request| GH["GitHub<br/>caismarjoao/LAIA2026"]
    end

    subgraph GHA["GitHub Actions"]
        CI["CI<br/>black · ruff · bandit · pytest"]
        CD["CD - Inference Docker<br/>build da imagem"]
        TR["Train<br/>(runner na VM)"]
        DM["Deploy Model<br/>verificação + rollback"]
    end

    GH -->|push / PR| CI
    CI -->|verde na main| CD
    GH -->|push na main em src/ ou configs/| TR
    TR -->|no fim do treino| DM
    CD -->|push da imagem| GHCR[("GHCR<br/>imagem de inferência")]

    subgraph VM["VM 10.17.0.220 (VPN)"]
        RAW[("Download BTS<br/>~/data/raw/bts<br/>2022–2026")]
        PRE["Pré-processamento<br/>+ features de outros voos"]
        STORE[("Lookup store<br/>~/lookup/store<br/>2024–2026")]
        MLF["MLflow<br/>tracking + Model Registry<br/>:5000"]
        API["API de inferência<br/>FastAPI :8080"]
        LOG[("Registo de predições<br/>SQLite")]
        EXP["Monitoring exporter<br/>drift · desempenho · subgrupos"]
        PROM["Prometheus"]
        AM["Alertmanager"]
        GRAF["Grafana :3000"]
    end

    TR --> PRE
    RAW --> PRE
    RAW -->|lookup refresh| STORE
    PRE -->|treino de 3 modelos<br/>+ quality gate| MLF
    CD -->|deploy_vm.sh| API
    GHCR --> API
    DM -->|alias champion| MLF
    DM -->|restart + smoke test| API
    MLF -->|carrega o champion| API
    STORE --> API
    API --> LOG
    LOG --> EXP
    API -->|/metrics| PROM
    EXP -->|/metrics| PROM
    PROM --> GRAF
    PROM -->|regras de alerta| AM
    AM --> DISC["Discord"]

    LB["Leaderboard"] -->|POST /classify| API
    LB -->|POST /labels<br/>ground truth| API
```

| Componente | O que faz | Código |
|---|---|---|
| Pré-processamento | Lê os CSV mensais da BTS (só as colunas configuradas), valida, limpa e calcula as features de outros voos com o corte `CRS_DEP_TIME - 30 min`. Escreve `data/processed/bts.parquet` | [`src/data/`](src/data/), [`configs/datasets/bts_flights_config.yaml`](configs/datasets/bts_flights_config.yaml) |
| Treino | Split temporal. Compara os modelos de [`configs/models.yaml`](configs/models.yaml) (HGB, Random Forest, Regressão Logística) e o baseline, e retreina o vencedor. Regista tudo no MLflow (métricas por classe e por subgrupo, matriz de confusão, commit, hash dos dados) | [`src/models/train_model.py`](src/models/train_model.py), [`src/models/tracking.py`](src/models/tracking.py) |
| Quality gate | Promove a versão nova a `champion` só se o macro-F1 subir pelo menos 0,002 e nenhum subgrupo (companhia, origem) piorar mais de 0,02 | [`src/models/promotion.py`](src/models/promotion.py) |
| API de inferência | Carrega o `champion` do Model Registry e valida o contrato do modelo. Calcula as features de outros voos a partir do lookup store e regista cada predição e cada label | [`src/inference/`](src/inference/), [contrato](src/inference/API_CONTRACT.md) |
| Lookup store | Parquet com o download 2024–2026. Aplica as mesmas funções do treino, com resultados conhecidos só antes do corte | [`src/inference/lookup.py`](src/inference/lookup.py), [`docs/features.md`](docs/features.md) |
| Monitorização | Métricas da API, drift das features, macro-F1 live a partir dos `/labels`, subgrupos, dashboards e alertas | [`src/monitoring/`](src/monitoring/), [`deploy/monitoring/`](deploy/monitoring/) |
| Deploy | Imagem Docker no GHCR, deploy na VM com smoke test, e deploy de modelos novos com rollback automático | [`deploy/`](deploy/), [`.github/workflows/`](.github/workflows/) |

## 2. Estrutura do repositório

```text
LAIA2026/
├── .github/workflows/
│   ├── ci.yml                  # Lint, segurança e testes em cada push e PR
│   ├── cd.yml                  # Build da imagem de inferência (GHCR) e deploy na VM
│   ├── train.yml               # Pré-processamento, lookup store e treino na VM
│   └── deploy-model.yml        # Deploy do novo champion, com rollback automático
├── configs/
│   ├── datasets/bts_flights_config.yaml   # Colunas, anos, limpeza, features, lookup
│   └── models.yaml             # Modelos comparados em cada treino e hiperparâmetros
├── data/                       # Fora do Git: raw/bts/<ano>/*.csv e processed/bts.parquet
├── deploy/
│   ├── docker-compose.vm.yml   # API, Prometheus, Alertmanager, Grafana e exporter na VM
│   ├── deploy_vm.sh            # Deploy de uma imagem nova (cd.yml)
│   ├── deploy_model.sh         # Deploy de um modelo novo e rollback (deploy-model.yml)
│   ├── model_registry.py       # Operações no Model Registry usadas pelo deploy
│   ├── smoke_test.py           # Teste ao /classify depois de cada deploy
│   └── monitoring/             # Scrape, regras de alerta, Alertmanager, dashboards
├── docker/                     # Dockerfiles de inferência, treino e MLflow
├── docs/                       # Features de outros voos, monitorização de subgrupos
├── notebooks/                  # EDA, feature engineering e experiências
├── scripts/                    # Smoke test, verificação da stack, calibração
├── src/
│   ├── data/                   # Carregamento, validação, limpeza e features
│   ├── models/                 # Treino, split, tuning, tracking e promoção
│   ├── inference/              # API FastAPI, contrato, lookup e registo de predições
│   └── monitoring/             # Drift, desempenho live, subgrupos, exporter, alertas
├── tests/                      # Testes unitários, de contrato, anti-leakage e de deploy
├── docker-compose.yml          # Stack local: MLflow, treino e inferência
├── README_VM.md                # Guia da VM: MLflow, deploy, monitorização, lookup
├── CONTRIBUTING.md             # Branches, commits, verificações locais e PRs
└── VERIFICACAO.md              # Checklist da stack local com Docker
```

As pastas `models/` e `monitoring/` na raiz são do template inicial. Os modelos em uso estão no Model Registry do MLflow e a monitorização está em `src/monitoring/`.

## 3. Instalação local

Requisitos: Python 3.13 (a versão da CI e das imagens Docker), Git e, para a stack local, Docker com Docker Compose.

```bash
git clone https://github.com/caismarjoao/LAIA2026.git
cd LAIA2026
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt  # treino, API, testes e ferramentas de lint
```

Para usar o MLflow da VM, copia o `.env.example` para `.env` e preenche as credenciais. O `.env` está no `.gitignore` e nunca vai para o Git:

```env
MLFLOW_TRACKING_URI=http://10.17.0.220:5000
MLFLOW_TRACKING_USERNAME=admin
MLFLOW_TRACKING_PASSWORD=<password>
DATA_PATH=./data/processed/bts.parquet
```

Sem `.env`, o treino usa um MLflow local em `http://localhost:5000`. Para o arrancar com Docker:

```bash
docker compose up -d --build mlflow   # UI em http://localhost:5000
```

A [checklist de verificação](VERIFICACAO.md) confirma a stack local passo a passo.

## 4. Dados

Os CSV mensais da BTS On-Time Performance ficam em `data/raw/bts/<ano>/`, uma pasta por ano (2022 a 2026). Estão fora do Git por causa do tamanho. Na VM estão em `/home/admin/data/raw/bts`.

| Anos | Uso |
|---|---|
| 2022–2023 | Treino e teste (split temporal) |
| 2024–2026 | Só o lookup store da API (voo anterior do avião, chegadas e partidas recentes na origem) |

O pré-processamento lê só as pastas e as colunas configuradas em [`bts_flights_config.yaml`](configs/datasets/bts_flights_config.yaml). Os campos posteriores à partida (`DEP_DELAY`, `ARR_DELAY`, ...) só servem para calcular as features de outros voos e o alvo. Depois disso são removidos.

```bash
python -m src.data.preprocessing_pipeline   # data/raw/bts → data/processed/bts.parquet
```

Para gerar o lookup store num PC (o workflow Train faz o mesmo na VM):

```bash
python -m src.inference.lookup refresh --raw data/raw/bts --out data/lookup
```

## 5. Treino

### 5.1. Localmente

```bash
python -m src.models.train_model
```

O comando lê `data/processed/bts.parquet` e regista os runs no MLflow configurado no `.env`. As variáveis de ambiente mais úteis:

| Variável | Por omissão | O que faz |
|---|---|---|
| `TRAIN_FRACTION` | `0.2` | Amostra do período de treino usada para comparar os modelos |
| `REFIT_FRACTION` | `1.0` | Amostra de todos os dados usada para retreinar o vencedor |
| `TRAIN_MODELS` | todos | Modelos a comparar, separados por vírgulas (ex.: `hist_gradient_boosting`) |
| `TRAIN_FEATURE_GROUPS` | todos | Grupos de features de outros voos. `none` = só as features do pedido |
| `MLFLOW_EXPERIMENT_NAME` | automático | `flight_delay_training_lookup`, ou `flight_delay_training` sem features de outros voos |

Exemplo de um treino rápido:

```bash
TRAIN_MODELS=hist_gradient_boosting TRAIN_FRACTION=0.1 REFIT_FRACTION=0.1 python -m src.models.train_model
```

Com Docker, o mesmo treino corre contra o MLflow local:

```bash
TRAIN_FRACTION=0.1 docker compose run --rm training
```

No fim, o treino mostra a tabela de comparação, a versão registada e a decisão do quality gate. Para promover uma versão à mão (por exemplo, num rollback):

```bash
python -m src.models.promote_model <versão>
```

### 5.2. Pelo workflow (na VM)

O workflow **Train** ([`train.yml`](.github/workflows/train.yml)) corre no runner da VM e faz pré-processamento, lookup store, treino, registo no MLflow e quality gate. Arranca de três formas:

| Gatilho | Modo |
|---|---|
| Push na `main` que muda `src/`, `configs/`, `requirements-*.txt` ou o Dockerfile de treino | Rápido: só o HGB, com 10% dos dados |
| **Actions** → **Train** → **Run workflow** | Completo: os 3 modelos comparados com 10% dos dados e o vencedor retreinado com 100% |
| `repository_dispatch` com `event_type: retrain` (por exemplo, depois de um alerta de drift) | Completo |

O resumo do run mostra a tabela de comparação e a decisão do quality gate. Os resultados ficam no MLflow em <http://10.17.0.220:5000>, nos experiments `flight_delay_training_lookup` e no modelo `flight-delay-classifier`. A navegação no MLflow está no [README_VM.md, secção 5](README_VM.md#5-ver-os-resultados-no-dashboard).

## 6. Usar a API (`/classify`)

### 6.1. Pedido e resposta

Cada instância é um registo BTS em bruto, com os nomes originais das colunas. Os campos usados pelo modelo são `FL_DATE`, `OP_UNIQUE_CARRIER`, `TAIL_NUM`, `OP_CARRIER_FL_NUM`, `ORIGIN_AIRPORT_ID`, `DEST_AIRPORT_ID`, `CRS_DEP_TIME` e `DISTANCE`. Os campos extra são ignorados e os campos em falta são imputados. A API calcula as features de outros voos, e estas nunca vêm do pedido.

```bash
curl -s -X POST http://10.17.0.220:8080/classify \
  -H "Content-Type: application/json" \
  -d '{
    "request_id": "exemplo-001",
    "mode": "sandbox",
    "instances": [
      {"FL_DATE": "2025-05-15", "OP_UNIQUE_CARRIER": "AA", "TAIL_NUM": "N101NN",
       "OP_CARRIER_FL_NUM": 1234, "ORIGIN_AIRPORT_ID": 12892, "DEST_AIRPORT_ID": 13303,
       "CRS_DEP_TIME": 830, "DISTANCE": 2342.0},
      {"FL_DATE": "2025-05-16", "OP_UNIQUE_CARRIER": "DL", "TAIL_NUM": "N123DL",
       "OP_CARRIER_FL_NUM": 456, "ORIGIN_AIRPORT_ID": 10397, "DEST_AIRPORT_ID": 12892,
       "CRS_DEP_TIME": 1745, "DISTANCE": 1946.0}
    ]
  }'
```

A resposta tem uma categoria por instância, pela mesma ordem do pedido:

```json
{"classifications": ["on_time", "moderate_delay"]}
```

As categorias deste exemplo são ilustrativas: dependem do modelo em produção. A resposta traz também o cabeçalho `X-Request-ID`, com o id com que o pedido foi registado.

| Status | Quando |
|---|---|
| `200` | Pedido válido, com 0 a 10 000 instâncias |
| `422` | JSON inválido, falta `instances`, ou um valor inválido (data, HHMM, distância negativa). O `detail[].loc` indica a instância e o campo |
| `500` | Falha na inferência: `{"detail": "Inference failed"}` |

### 6.2. Outros endpoints

| Endpoint | Resposta |
|---|---|
| `GET /health` | `{"status": "ok", "model": {"name", "alias", "version"}, "lookup": {...}}` |
| `GET /features` | Features esperadas pelo modelo carregado |
| `POST /labels` | Ground truth enviado pelo leaderboard depois de cada pedido, guardado para calcular o macro-F1 live |
| `GET /metrics` | Métricas Prometheus |

O contrato completo, com regras de validação, erros, `/labels` e métricas, está em [`src/inference/API_CONTRACT.md`](src/inference/API_CONTRACT.md).

### 6.3. Correr a API localmente

A API carrega o alias `champion` do MLflow configurado. Se o modelo usar features de outros voos, também precisa do lookup store ([secção 4](#4-dados)). Sem ele, recusa arrancar.

```bash
export MLFLOW_TRACKING_URI=http://localhost:5000   # ou o MLflow da VM
export LOOKUP_STORE_PATH=data/lookup
export PREDICTION_LOG_PATH=logs/predictions.db      # opcional
uvicorn src.inference.api:app --port 8000
```

Para confirmar que está a responder bem:

```bash
INFERENCE_URL=http://127.0.0.1:8000 python -m scripts.smoke_test
```

## 7. Deploy

Há dois fluxos, que partilham o grupo de concorrência `inference-production` e por isso nunca reiniciam a API ao mesmo tempo:

| Fluxo | Quando | O que faz |
|---|---|---|
| **Código**: `CI` → `CD - Inference Docker` | Merge na `main` com a CI verde | Faz o build da imagem de inferência e publica-a no GHCR. Depois instala-a na VM com [`deploy_vm.sh`](deploy/deploy_vm.sh) (API e monitorização) e corre o smoke test. Se o smoke test falhar, a imagem não é registada como atual |
| **Modelo**: `Train` → `Deploy Model` | Fim de cada treino na `main` em que o `champion` mudou | Testa o modelo novo num contentor temporário antes de tocar na API e reinicia a API. Confirma `/health` e o smoke test. Se falhar, faz **rollback automático** do alias `champion` e da API |

Rollback manual:
- **modelo:** **Actions** → **Deploy Model** → **Run workflow** com `model_version`;
- **imagem:** **Actions** → **CD - Inference Docker** → **Run workflow** com `image_ref` igual a `~/flight-delay-inference/previous-image.txt`.

Os detalhes estão no [README_VM.md, secção 5.2](README_VM.md#52-deploy-de-novos-modelos-e-rollback).

Na VM, a stack corre em Docker com `network_mode: host`:

| Serviço | Endereço |
|---|---|
| API de inferência | `http://10.17.0.220:8080` |
| MLflow | `http://10.17.0.220:5000` (login) |
| Grafana | `http://10.17.0.220:3000` (login) |
| Prometheus | `127.0.0.1:9090`, só dentro da VM ou por túnel SSH |
| Alertmanager | `127.0.0.1:9093`, só dentro da VM ou por túnel SSH |

Os segredos ficam nos *secrets* do GitHub e nunca no repositório:
- `MLFLOW_TRACKING_USERNAME` e `MLFLOW_TRACKING_PASSWORD`: acesso ao MLflow;
- `GRAFANA_ADMIN_PASSWORD`: login no Grafana;
- `DISCORD_WEBHOOK_URL`: notificações no Discord.

## 8. Monitorização e alertas

Com a VPN ligada, abre o Grafana em <http://10.17.0.220:3000> (utilizador `admin`). Se o porto estiver bloqueado, usa o túnel SSH:

```bash
ssh -L 3000:127.0.0.1:3000 -L 9090:127.0.0.1:9090 admin@10.17.0.220
```

| Dashboard (pasta **Flight Delay**) | Mostra |
|---|---|
| **Flight Delay API - System** | Pedidos, latência p50/p95, erros 4xx/5xx, tamanho dos lotes, CPU e memória |
| **Flight Delay - Model Performance & Drift** | Macro-F1 live contra o baseline, por classe, por dia e por companhia, origem e versão; drift das features (PSI/KS/qui-quadrado); subgrupos |
| **Flight Delay - Alerts** | Alertas ativos e entregas no Discord |

- **Métricas da API:** em `/metrics`, recolhidas pelo Prometheus a cada 15 s.
- **Monitoring exporter:** cruza periodicamente o registo de predições com os `/labels` (macro-F1 live, drift e subgrupos) e expõe os resultados ao Prometheus.
- **Alertas:** as regras em [`deploy/monitoring/prometheus/rules/`](deploy/monitoring/prometheus/rules/) cobrem sistema, desempenho, drift e subgrupos. O Alertmanager envia-os para o Discord, com a categoria e a ação recomendada. Para testar a notificação: `python -m src.monitoring.alert_demo test`.

Guia completo da monitorização: [README_VM.md, secção 8](README_VM.md#8-monitorização-prometheus-e-grafana). Monitorização de subgrupos: [`docs/subgroup_monitoring.md`](docs/subgroup_monitoring.md).

## 9. Versionamento dos dados (DVC)

O projeto **ainda não usa DVC**. A configuração do DVC com remote na VM, o pipeline `dvc.yaml` e o retreino versionado são issues bónus em aberto (#52, #69, #80).

Até lá, a versão dos dados é rastreada no MLflow. Cada run de treino guarda as tags:
- `data_md5`: hash do `bts.parquet` usado, o mesmo valor que o DVC guardaria num ficheiro `.dvc`;
- `data_version`: os primeiros 12 caracteres de `data_md5`;
- `git_commit`: commit do código.

O download BTS é fixo. A config ([`bts_flights_config.yaml`](configs/datasets/bts_flights_config.yaml)) define exatamente que anos e colunas são lidos. Com o mesmo download, o mesmo commit e a mesma config, o `bts.parquet` é reproduzível.

## 10. Qualidade, testes e CI

Cada push e cada pull request correm a CI ([`ci.yml`](.github/workflows/ci.yml)):
- **Lint and Security:** `black --check`, `ruff check` e `bandit`, com versões fixadas em [`requirements-lint.txt`](requirements-lint.txt);
- **Tests:** `pytest` com cobertura mínima de 85%.

Todas as alterações entram na `main` por pull request revisto e com a CI verde.

```bash
black src/ tests/ scripts/ deploy/ monitoring/
ruff check .
bandit -r src/ deploy/ scripts/ -c pyproject.toml --severity-level medium
python -m pytest tests/ --cov=src --cov-fail-under=85
```

As convenções de branches, commits e PRs estão em [CONTRIBUTING.md](CONTRIBUTING.md).

## 11. Relatório e documentação

- **Relatório final:** entregue à parte. Não está neste repositório.
- [README_VM.md](README_VM.md): VM, MLflow, Model Registry, deploy, registo de predições, drift, monitorização e lookup.
- [src/inference/API_CONTRACT.md](src/inference/API_CONTRACT.md): contrato do `/classify` e do `/labels`.
- [docs/features.md](docs/features.md): features de outros voos e regra anti-leakage.
- [docs/subgroup_monitoring.md](docs/subgroup_monitoring.md): monitorização por subgrupo.
- [VERIFICACAO.md](VERIFICACAO.md): checklist da stack local.
- [CONTRIBUTING.md](CONTRIBUTING.md): como contribuir.
