# LAIA2026 — MLOps: previsão de atrasos de voos

Projeto do Laboratório de Inteligência Artificial Avançada. O sistema classifica cada voo comercial dos EUA em **`on_time`** (≤ 14 min de atraso à chegada), **`moderate_delay`** (15–59 min) ou **`severe_delay`** (≥ 60 min), a partir dos dados públicos do BTS (*On-Time Performance*). Cobre o ciclo completo: dados e features sem leakage, treino rastreado no MLflow com quality gate, API servida numa VM com deploy automático e rollback, e monitorização em produção com as labels que o leaderboard devolve.

**Métrica:** macro-F1 (a do leaderboard), sempre comparada com o baseline "sempre `on_time`".

| Modelo em produção (champion) | Features | Macro-F1 no teste (jul–dez 2023) | Baseline |
|---|---|---|---|
| v32, HistGradientBoosting | 8 campos do pedido + 13 features de outros voos (lookup) | **0,545** | 0,298 |
| v20, Random Forest (anterior) | 8 campos do pedido | 0,393 | 0,298 |

Equipa: Alexandra Marques ([@Xaneca](https://github.com/Xaneca)), Beatriz Mourato ([@BeatrizMourato](https://github.com/BeatrizMourato)), João Cascais ([@caismarjoao](https://github.com/caismarjoao)) e Thales Lopes ([@Roman-elli](https://github.com/Roman-elli)).

## Arquitetura

```mermaid
flowchart LR
    subgraph DATA["Dados"]
        BTS[("BTS 2022–2026<br/>CSV mensais")]
        PRE["Pré-processamento<br/>limpeza · features · alvo"]
        PQ[("bts.parquet<br/>2022–2023")]
        STORE[("Lookup store<br/>Parquet por dia<br/>2024–2026")]
        BTS --> PRE --> PQ
        BTS --> STORE
    end

    subgraph GH["GitHub Actions"]
        CI["CI<br/>lint · bandit · testes"]
        TRAIN["Train<br/>modelos · seleção · gate"]
        CD["CD<br/>imagem da API"]
        DEP["Deploy Model<br/>check · smoke · rollback"]
        CI --> CD
        TRAIN --> DEP
    end

    subgraph VM["VM (self-hosted runner)"]
        MLF[("MLflow<br/>tracking + Registry")]
        API["FastAPI<br/>/classify · /labels · /health"]
        LOG[("SQLite<br/>predições + labels")]
        MON["Exporter<br/>macro-F1 · drift · subgrupos"]
        PROM["Prometheus +<br/>Alertmanager"]
        GRAF["Grafana"]
        API --> LOG --> MON --> PROM --> GRAF
    end

    LB(["Leaderboard"])
    DISC(["Discord"])

    PQ --> TRAIN
    TRAIN -- "runs, modelo, champion" --> MLF
    MLF -- "modelo champion" --> API
    STORE -- "features de outros voos" --> API
    CD --> API
    DEP --> API
    LB -- "/classify (live, sandbox)" --> API
    LB -- "/labels (dia seguinte)" --> API
    PROM -- "alertas" --> DISC
```

1. **Dados:** 2022–2023 treina e testa (split temporal: teste a partir de jul/2023). 2024–2026 nunca entra no treino e é só a fonte do lookup na inferência.
2. **Treino** (`Train`): treina todos os modelos de `configs/models.yaml`, escolhe o melhor por macro-F1 e regista-o no Model Registry. Só é promovido a `champion` se ganhar ao champion atual no mesmo holdout (quality gate) sem piorar nenhum subgrupo.
3. **Deploy** (`Deploy Model`): valida o novo champion antes de o servir, reinicia a API, corre um smoke test e, se algo falhar, volta à versão anterior.
4. **Inferência:** a API carrega o `champion` do Registry e calcula as features de outros voos com o lookup store, com o mesmo código do treino.
5. **Monitorização:** cada predição e cada label ficam no SQLite. O exporter calcula o macro-F1 live, o drift das entradas e a degradação por companhia e aeroporto; o Prometheus avalia as regras de alerta e o Alertmanager envia-as para o Discord. Os alertas de desempenho, drift e subgrupos levam a indicação `action: retrain`; o retreino em si é lançado à mão ou por `repository_dispatch`.

## Estrutura do repositório

```text
.github/workflows/   ci.yml, cd.yml, train.yml, deploy-model.yml
configs/             dataset (colunas, alvo, filtros, features, lookup), modelos, treino
src/data/            leitura, validação, limpeza, features de calendário e de outros voos
src/models/          split temporal, fábrica de modelos, treino, tuning, quality gate e promoção
src/inference/       API (FastAPI), esquemas, contrato do modelo, lookup store, registo de predições
src/monitoring/      macro-F1 live, drift, subgrupos, exporter para o Prometheus
deploy/              deploy na VM, deploy de modelos com rollback, smoke test, Prometheus/Grafana/Alertmanager
docker/              imagens de treino, inferência e MLflow
scripts/             calibração dos limiares de subgrupos, evidência do leaderboard, smoke test
tests/               testes unitários, de integração e anti-leakage (pytest)
docs/                features e anti-leakage, monitorização por subgrupos, evidência do leaderboard
notebooks/           EDA, feature engineering e experiências
```

## Instalação

Requer Python 3.13 e, para os serviços, Docker.

```bash
git clone https://github.com/caismarjoao/LAIA2026.git
cd LAIA2026
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                  # endereço e credenciais do MLflow
```

As imagens Docker usam as versões fixadas em `requirements-model.txt`, `requirements-training.txt` e `requirements-inference.txt`.

## Dados

Os ficheiros mensais do BTS ficam em `data/raw/bts/<ano>/<ano>_<mês>.csv` (2022 a 2026). Só são lidas as colunas de `source.columns` em [`configs/datasets/bts_flights_config.yaml`](configs/datasets/bts_flights_config.yaml), que aceita os nomes dos ficheiros PREZIP e os do formulário TranStats.

```bash
python -m src.data.preprocessing_pipeline        # data/processed/bts.parquet (2022–2023)
python -m src.inference.lookup refresh --raw data/raw/bts --out data/lookup   # lookup store (2024+)
```

O pré-processamento remove voos cancelados e desviados, calcula as features e o alvo, e descarta os resultados do próprio voo antes de gravar. As features de outros voos só usam resultados conhecidos antes do momento da previsão (`CRS_DEP_TIME − lead_minutes`, 30 min). Definições, evidência e provas anti-leakage: [`docs/features.md`](docs/features.md).

## Treino

```bash
python -m src.models.train_model
```

Lê `data/processed/bts.parquet`, faz o split temporal, treina cada modelo de `configs/models.yaml` num run MLflow e regista o melhor. Variáveis úteis: `TRAIN_FRACTION`, `SPLIT_DATE`, `TRAIN_MODELS`. Na VM, o treino corre no workflow **Train** a cada merge que mude `src/`, `configs/` ou as dependências, ou manualmente (Actions → Train → Run workflow). Guia completo do MLflow e do Registry: [`README_VM.md`](README_VM.md).

## Utilização da API

Em produção: `http://10.17.0.220:8080` (VPN). Localmente, com o MLflow e a API em Docker (a API serve o `champion` do MLflow configurado; se esse modelo usar as features de outros voos, precisa também do lookup store em `LOOKUP_STORE_PATH`, como em `deploy/docker-compose.vm.yml`):

```bash
docker compose up -d mlflow inference      # API em http://127.0.0.1:8000
```

```bash
curl -s http://127.0.0.1:8000/health
curl -s -X POST http://127.0.0.1:8000/classify -H "Content-Type: application/json" -d '{
  "request_id": "exemplo-1",
  "instances": [{"FL_DATE": "2024-02-29", "OP_UNIQUE_CARRIER": "AA", "TAIL_NUM": "N101NN",
                 "OP_CARRIER_FL_NUM": 1234, "ORIGIN_AIRPORT_ID": 12892,
                 "DEST_AIRPORT_ID": 13303, "CRS_DEP_TIME": 830, "DISTANCE": 2342.0}]
}'
# {"classifications": ["on_time"]}
```

| Endpoint | Função |
|---|---|
| `POST /classify` | Uma classe por voo, pela mesma ordem. Campos extra são ignorados; pedidos inválidos dão 422 |
| `POST /labels` | Recebe as labels e os resultados reais que o leaderboard envia no dia seguinte |
| `GET /health` | Modelo servido (nome, alias, versão) e estado do lookup store |
| `GET /features` | Campos que o modelo servido usa |
| `GET /metrics` | Métricas para o Prometheus |

Contrato completo (validação, imputação, erros): [`src/inference/API_CONTRACT.md`](src/inference/API_CONTRACT.md).

## CI/CD

| Workflow | Quando corre | O que faz |
|---|---|---|
| **CI** (`ci.yml`) | Cada push e cada PR para a `main` | Job bloqueante de lint e segurança (black, ruff, bandit) e testes com cobertura mínima de 85% |
| **CD** (`cd.yml`) | CI verde na `main` | Publica a imagem da API no GHCR e faz deploy na VM |
| **Train** (`train.yml`) | Merge que muda código, configs ou dependências; manual; `repository_dispatch: retrain` | Pré-processa, reconstrói o lookup store se preciso, treina, avalia o quality gate e promove |
| **Deploy Model** (`deploy-model.yml`) | Fim do Train, se o champion mudou; manual (inclui rollback para uma versão) | Verifica o modelo antes, reinicia a API, corre o smoke test e faz rollback se falhar |

Regras de branches, commits e PRs: [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Monitorização

- **Registo:** cada pedido, predição e label ficam no SQLite da API (volume persistente). O tráfego `live` e o `sandbox` são separados.
- **Desempenho:** macro-F1 e accuracy live contra o baseline, por janela, por dia, por versão do modelo, por companhia e por aeroporto de origem (`src/monitoring/performance.py`, [`docs/subgroup_monitoring.md`](docs/subgroup_monitoring.md)).
- **Drift:** PSI, KS e χ² das entradas, e categorias nunca vistas, contra a distribuição do treino (`src/monitoring/drift.py`).
- **Alertas:** regras do Prometheus para disponibilidade, erros, latência, desempenho, drift e subgrupos, com notificação no Discord. Dashboards no Grafana (`http://10.17.0.220:3000`).
- **Evidência do leaderboard** (macro-F1 por ronda, versões comparadas nos mesmos voos, análise de drift): [`docs/leaderboard_evidence.md`](docs/leaderboard_evidence.md).

## Testes e qualidade

```bash
black --check src/ tests/ scripts/ deploy/ monitoring/
ruff check .
bandit -r src/ deploy/ scripts/ -c pyproject.toml --severity-level medium
python -m pytest tests/ --cov=src --cov-fail-under=85
```

Os testes cobrem o pré-processamento, as features (com propriedades anti-leakage: mudar um resultado depois do corte nunca muda uma feature, incluindo fusos horários e a linha de data), o treino e a promoção, a API, o lookup, o deploy e a monitorização.

## Documentação

| Documento | Conteúdo |
|---|---|
| [`README_VM.md`](README_VM.md) | VM, MLflow, Registry, deploy e rollback, registo de predições, Prometheus/Grafana, lookup |
| [`docs/features.md`](docs/features.md) | Features, regras anti-leakage e evidência de cada uma |
| [`docs/subgroup_monitoring.md`](docs/subgroup_monitoring.md) | Degradação por companhia e aeroporto e calibração dos limiares |
| [`docs/leaderboard_evidence.md`](docs/leaderboard_evidence.md) | Evidência de deployment, macro-F1 live e drift |
| [`src/inference/API_CONTRACT.md`](src/inference/API_CONTRACT.md) | Contrato da API |
| [`CONTRIBUTING.md`](CONTRIBUTING.md) | Branches, commits, PRs e revisão |
