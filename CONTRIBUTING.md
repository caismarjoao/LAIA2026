# Como contribuir

Todas as alterações à `main` entram por **pull request revisto, com a CI verde** (Issue #49). Este guia descreve as convenções que a equipa já usa no histórico do repositório.

## Fluxo de trabalho

1. **Issue primeiro.** Cada alteração parte de um issue com âmbito claro (ou é um `fix` pequeno e explicado no PR).
2. **Branch a partir da `main` atualizada:**
   ```bash
   git checkout main && git pull --ff-only
   git checkout -b feature/issue71-subgroup-monitoring
   ```
3. **Commits pequenos**, um por alteração lógica, com a convenção abaixo.
4. **Verificações locais** (secção seguinte) antes do push.
5. **Pull request para a `main`**, com o template preenchido e revisão pedida a um colega.
6. **Merge** quando houver 1 aprovação e a CI estiver verde. Depois, **apagar o branch** (o GitHub oferece o botão no fim do PR).

## Nomes de branch

`<tipo>/issue<NN>-<descricao-curta>`, em minúsculas e com hífenes:

| Prefixo | Quando | Exemplo |
|---|---|---|
| `feature/` | Funcionalidade nova de um issue | `feature/issue68-anti-leakage-tests` |
| `fix/` | Correção de um erro | `fix/train-refit-memory`, `fix/issue89-to-main` |
| `docs/` | Só documentação | `docs/issue81-report` |

O número do issue no nome liga o branch ao issue e torna o histórico fácil de seguir.

## Mensagens de commit

[Conventional Commits](https://www.conventionalcommits.org/), em inglês, no imperativo:

```
<tipo>(<âmbito>): <descrição curta> (#<issue>)

<corpo opcional: o porquê da alteração, decisões, números medidos>
```

| Tipo | Uso | Exemplo do histórico |
|---|---|---|
| `feat` | Funcionalidade nova | `feat(inference): previous-flight lookup service (#61)` |
| `fix` | Correção | `fix(data): lower preprocessing peak memory (Train killed with exit 137)` |
| `test` | Só testes | `test(features): anti-leakage tests and date-line fix (#68)` |
| `docs` | Só documentação | `docs(features): impact of the date-line fix measured on the full 2022-2023 data (#68)` |
| `ci` | Workflows do GitHub Actions | `ci(train): reduce automatic training sample to 10% (TRAIN_FRACTION=0.1)` |
| `refactor`, `perf`, `style`, `build`, `chore` | Reestruturação sem mudar comportamento, desempenho, formatação, dependências e imagens, manutenção | |

- O **âmbito** é a parte do projeto: `data`, `features`, `models`, `inference`, `monitoring`, `cd`, `train`, ...
- A primeira linha tem até cerca de 72 caracteres. O corpo explica **porquê**; o diff já mostra o quê.
- Trabalho feito com outra pessoa (ou com um assistente) leva `Co-Authored-By:` no fim.

## Verificações locais

As mesmas da CI, com as versões fixadas em `requirements-lint.txt` e a configuração em `pyproject.toml`:

```bash
pip install -r requirements.txt            # inclui requirements-lint.txt

black src/ tests/ scripts/ deploy/ monitoring/   # formata
ruff check . --fix                               # lint (corrige o que for seguro)
bandit -r src/ deploy/ scripts/ -c pyproject.toml --severity-level medium
python -m pytest tests/ --cov=src --cov-fail-under=85
```

- **Ruff:** pyflakes e pycodestyle (`F`, `E`, `W`), bugbear (`B`), ordem dos imports (`I`) e complexidade (`C90`, máximo 10).
- **Bandit:** avisos de severidade média ou alta fazem falhar a CI. Uma exceção justificada leva `# nosec <id>` na linha, com um comentário na linha anterior a explicar porquê (exemplo em `src/inference/prediction_log.py`).
- **Exceções de lint** (`# noqa: <regra>`) só com motivo no próprio comentário.

## Pull requests

- **Um issue por PR**, com `Closes #NN` (ou `Refs #NN`). PRs pequenos são revistos mais depressa e melhor.
- **Descrição:** o template pede o resumo, o issue, como foi testado (comandos e números) e uma checklist. Assinala os efeitos noutras partes do sistema (treino, deploy, contrato da API, monitorização).
- **Branch atualizado:** antes do merge, traz a `main` para o branch (`git merge origin/main`, ou `git rebase` se o branch ainda não foi partilhado) e resolve os conflitos no branch, não na `main`.
- **Revisão:** pelo menos 1 aprovação de outro membro. Quem revê confirma que a CI está verde, lê o diff e deixa comentários concretos.
- **PRs em cadeia** (base noutro branch que não a `main`): quando o PR de base entrar, muda a base do PR seguinte para a `main` **antes** de o integrar. Caso contrário, é integrado no branch antigo e nunca chega à `main`, como aconteceu com o #124, reaplicado no #126.
- **Depois do merge:** apaga o branch, para o GitHub mudar automaticamente a base dos PRs que dependiam dele.

## CI e efeitos de um merge

| Workflow | Quando corre | O que verifica ou faz |
|---|---|---|
| CI, job **Lint and Security** | Cada push e cada PR | `black`, `ruff`, `bandit` |
| CI, job **Tests** | Cada push e cada PR | `pytest` com cobertura ≥ 85 %, build da imagem de inferência |
| **Train** | Push para a `main` que mude `src/**`, `requirements-*.txt` (exceto `requirements-lint.txt`), o Dockerfile de treino ou o próprio workflow | Pré-processamento e treino na VM |
| **CD** | Depois de uma CI verde na `main` | Publica a imagem e faz o deploy na VM, com smoke test |

A VM tem **um único runner**: um Train na `main` ocupa-o (cerca de 30 minutos) e o deploy espera por ele.

## Proteção da `main`

Configurada pelo administrador do repositório em **Settings** → **Branches** → regra para `main`:

- **Require a pull request before merging**, com **1 approval** e **Dismiss stale pull request approvals when new commits are pushed**.
- **Require status checks to pass before merging:** `Lint and Security` e `Tests`, com **Require branches to be up to date before merging**.
- **Do not allow bypassing the above settings**, para que a regra valha também para os administradores.
- Sem force push nem eliminação da `main`.

## Segredos e dados

- **Nunca** entram no repositório credenciais, tokens, `.env` nem dados. `data/` (incluindo os ficheiros BTS em `data/raw/bts`), `mlruns/`, `logs/` e `.env` estão no `.gitignore`; antes de `git add`, confirme com `git status` que só entram os ficheiros do issue.
- **Segredos da CI e do deploy:** ficam nos *secrets* do GitHub (`MLFLOW_TRACKING_*`, `GRAFANA_ADMIN_PASSWORD`, ...).
- **Se um segredo for parar a um commit:** troca-o de imediato. Apagá-lo do histórico não chega, porque já foi publicado.
