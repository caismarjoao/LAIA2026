## Resumo

<!-- O que muda e porquê, em 2–5 linhas. Decisões que o revisor deve validar. -->

## Issue

Closes #
<!-- Use "Refs #N" se o PR não fecha o issue. Um PR por issue sempre que possível. -->

## Como foi testado

<!-- Testes novos ou alterados, comandos corridos e resultados (números, não "funciona").
     Para mudanças na VM, no treino ou no deploy: o que foi verificado e onde. -->

- [ ] `black --check src/ tests/ scripts/ deploy/ monitoring/`
- [ ] `ruff check .`
- [ ] `bandit -r src/ deploy/ scripts/ -c pyproject.toml --severity-level medium`
- [ ] `python -m pytest tests/ --cov=src --cov-fail-under=85`

## Checklist

- [ ] O branch segue a convenção (`feature/issueNN-descricao`, `fix/...`) e está atualizado com a `main`
- [ ] Os commits seguem `tipo(âmbito): descrição (#NN)` (ver `CONTRIBUTING.md`)
- [ ] Há testes para o comportamento novo ou corrigido
- [ ] A documentação foi atualizada (README, `docs/`, docstrings), se aplicável
- [ ] Nenhum segredo, credencial, `.env` ou ficheiro de dados (`data/`, `mlruns/`) entra no commit
- [ ] Efeitos noutras partes estão assinalados: treino (dispara o Train), deploy, API (`API_CONTRACT.md`), monitorização
- [ ] Foi pedida revisão a pelo menos um colega
