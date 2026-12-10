# Guia da VM e do MLflow

Como entrar na VM, confirmar que o MLflow está a correr, treinar o modelo e ver os resultados no Dashboard.

| | |
|---|---|
| **IP da VM** | `10.17.0.220` |
| **Entrar por SSH** | utilizador `admin`, password `<password>` |
| **Dashboard do MLflow** | <http://10.17.0.220:5000>, utilizador `Admin`, password `<password>` |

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
MLFLOW_TRACKING_USERNAME=Admin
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
   - **Username:** `Admin` (com "A" maiúsculo)
   - **Password:** `<password>`
4. Em **Experiments**, abre `flight_delay_training`. Cada treino aparece como um run `multi_model_temporal_split`; expande-o para ver um run por modelo e abre `comparison/models.csv` para a tabela de comparação.
5. Em **Models**, abre `flight-delay-classifier` para ver as versões registadas do modelo.

## Problemas comuns

| O que acontece | Causa provável | O que fazer |
|---|---|---|
| O SSH, o treino ou o Dashboard ficam à espera até dar timeout | VPN desligada ou MLflow parado | Liga a VPN e segue os passos da [secção 2](#2-ver-se-o-mlflow-está-a-correr) |
| O treino mostra `A ligar ao MLflow em http://localhost:5000` | Falta o `.env` ou o URI não está preenchido | Segue o [passo 4.1](#41-preencher-o-env) |
| Erro `401` ou de autenticação no treino | Credenciais erradas no `.env` | Confirma o `MLFLOW_TRACKING_USERNAME` e o `MLFLOW_TRACKING_PASSWORD` |
| `ModuleNotFoundError: No module named 'src'` | Corrido da pasta errada ou sem `-m` | Corre `python -m src.models.train` na raiz do repositório |
| `FileNotFoundError` em `bts.parquet` | Faltam os dados processados | Segue o [passo 4.3](#43-confirmar-que-tens-os-dados) |
