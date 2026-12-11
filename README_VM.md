# Guia da VM e do MLflow

Como entrar na VM, confirmar que o MLflow está a correr, treinar o modelo e ver os resultados no Dashboard.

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
4. Em **Experiments**, abre `flight_delay_training`. Cada treino aparece como um run `multi_model_temporal_split`; expande-o (**+** à esquerda do nome) para ver um run por modelo (`stage=selection`) e o run `refit_<modelo>` (`stage=refit`). Abre `comparison/models.csv` no run pai para a tabela de comparação.
5. Em **Models**, abre `flight-delay-classifier` para ver as versões registadas do modelo (ver secção 5.1).

### 5.1. Model Registry: versões, aliases e tags

Cada treino (`python -m src.models.train_model`, também corrido pelo workflow **Train** em cada push para a `main`) faz:

1. **Seleção:** treina os modelos de `configs/models.yaml` (ou só os de `TRAIN_MODELS`) numa amostra `TRAIN_FRACTION` do período de treino (< 2023-07-01) e avalia-os no teste (>= 2023-07-01). Ganha o melhor `test_f1_macro`; em empate técnico (diferença <= 0.005) ganha o mais leve.
2. **Retreino:** o vencedor é treinado de novo, com os mesmos hiperparâmetros, em **todos os dados** (treino + teste, amostra `REFIT_FRACTION`), para o modelo em produção conhecer também os meses mais recentes. Este modelo já viu o teste, por isso não tem métricas de teste próprias: usa as do run de seleção.
3. **Registo:** o modelo retreinado é registado como uma nova versão de `flight-delay-classifier`.

**Nome e versões.** Há um único modelo registado, `flight-delay-classifier` (variável `MODEL_NAME`). Cada treino cria uma versão nova (1, 2, 3, …), que nunca é alterada nem apagada.

**Aliases** (nomes que apontam para uma versão e mudam de sítio):

| Alias | Aponta para | Quem o muda |
|---|---|---|
| `staging` | A última versão treinada, seja melhor ou não | O treino, sempre |
| `champion` | A versão servida pela API (`MODEL_ALIAS`) | O treino, só se o `test_f1_macro` da nova versão for maior; ou à mão (rollback) |

**Tags de cada versão:**

| Tag | Significado |
|---|---|
| `model_name` | Algoritmo (ex.: `hist_gradient_boosting`) |
| `test_f1_macro`, `test_accuracy`, `test_balanced_accuracy`, `test_f1_weighted` | Métricas de teste do run de seleção |
| `selection_metric` | Métrica usada para escolher e promover (`test_f1_macro`) |
| `selection_run_id` | Run onde essas métricas foram medidas |
| `refit_run_id` | Run que treinou o modelo registado |
| `parent_run_id` | Run pai do treino (tabela de comparação) |
| `git_commit` | Commit do código usado |
| `data_version`, `data_md5` | Versão (MD5) do ficheiro de dados |
| `train_fraction`, `refit_fraction` | Amostras usadas na seleção e no retreino |
| `refit_n_rows`, `refit_date_range` | Número de voos e intervalo de datas do retreino |

**Rollback:** para voltar a servir uma versão anterior, passa-lhe o alias `champion` e reinicia a API:

```bash
python -m src.models.promote_model <versao>
```

**Variáveis do treino:**

| Variável | Por omissão | Significado |
|---|---|---|
| `TRAIN_FRACTION` | `0.2` | Amostra do período de treino usada na seleção |
| `TRAIN_MODELS` | vazio (= todos) | Modelos a comparar, separados por vírgulas |
| `REFIT_FRACTION` | `1.0` | Amostra de todos os dados usada no retreino do vencedor |

> **Modo rápido:** neste momento o `.github/workflows/train.yml` define `TRAIN_MODELS=hist_gradient_boosting` e `REFIT_FRACTION=0.1`, para os treinos automáticos serem curtos. Para voltar ao fluxo completo (os 3 modelos e o retreino com 100%), basta apagar essas duas linhas do bloco `env` do passo **Treino**.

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

## Problemas comuns

| O que acontece | Causa provável | O que fazer |
|---|---|---|
| O SSH, o treino ou o Dashboard ficam à espera até dar timeout | VPN desligada ou MLflow parado | Liga a VPN e segue os passos da [secção 2](#2-ver-se-o-mlflow-está-a-correr) |
| O treino mostra `A ligar ao MLflow em http://localhost:5000` | Falta o `.env` ou o URI não está preenchido | Segue o [passo 4.1](#41-preencher-o-env) |
| Erro `401` ou de autenticação no treino | Credenciais erradas no `.env` | Confirma o `MLFLOW_TRACKING_USERNAME` e o `MLFLOW_TRACKING_PASSWORD` |
| `ModuleNotFoundError: No module named 'src'` | Corrido da pasta errada ou sem `-m` | Corre `python -m src.models.train` na raiz do repositório |
| `FileNotFoundError` em `bts.parquet` | Faltam os dados processados | Segue o [passo 4.3](#43-confirmar-que-tens-os-dados) |
