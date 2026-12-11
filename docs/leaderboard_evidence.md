# Evidência do leaderboard: deployment, macro-F1 live e drift (Issue #97)

Esta secção junta a evidência para o relatório: o que o leaderboard enviou à API, o macro-F1 que obtivemos em cada ronda e se há drift ou degradação. Todos os números saem de [`docs/evidence/`](evidence/) e as figuras de [`docs/figures/leaderboard/`](figures/leaderboard/), gerados por [`scripts/leaderboard_evidence.py`](../scripts/leaderboard_evidence.py) (ver [Como reproduzir](#como-reproduzir)). A métrica é sempre o **macro-F1** do leaderboard (`src/monitoring/performance.py`), sempre ao lado do baseline "sempre `on_time`" nos mesmos voos.

Dados: registo de predições e labels da VM às 22:11 UTC de 11/12/2026. Nessa altura serviam o champion **v20** (Random Forest) e o staging **v30** (HGB, recusado pelo quality gate). A **v9** (HGB) foi o champion anterior.

## Resumo

- **O deployment funcionou em todas as rondas recebidas.** Todos os pedidos foram respondidos (status 200) e registados, e as predições reproduzem-se a 100% a partir do Model Registry.
- **Macro-F1 live das rondas com label:** entre 0,251 e 0,328, contra um baseline de 0,288–0,304. A v9 ficou acima do baseline nas 3 rondas que serviu, a v20 abaixo nas 3 seguintes.
- **Isto não é drift.** O valor live é uma tarde de um único dia. Nos 184 dias do teste (jul–dez 2023), a mesma janela horária dá à v20 uma média de 0,316 ± 0,058, e o valor live (0,271) fica no **percentil 17**. Em todo o ano de 2024, nunca usado no treino, a v20 tem 0,387 contra 0,393 no teste: a queda é de apenas −0,005.
- **Um dia de leaderboard não chega para escolher um modelo.** Nos mesmos voos live, a v9 bate a v20 por +0,032 (IC 95% [0,022; 0,043]). Em 2024 inteiro acontece o contrário: a v20 bate a v9 por +0,012 e é a versão mais estável. A promoção decidida no teste de 6 meses estava certa.
- **Fraqueza real do modelo:** com `class_weight: balanced`, o modelo prevê atrasos demais. Nos voos live prevê `on_time` em 27% dos casos, quando 79% o são. Por isso fica perto do baseline em janelas pequenas. As features de outros voos (#132) são a resposta: valem +0,09 offline ([features.md](features.md)).

## 1. O que o leaderboard envia

| Tráfego | Pedidos | Voos | Com label | Conteúdo |
|---|---|---|---|---|
| `sandbox` | 107 | 107 000 | 107 000 | Sempre os mesmos 1 000 voos (31/01/2024, partidas 20:45–23:59). Label imediata |
| `live` | 16 | 16 000 | 6 000 | Replay de 24 h de partidas, de 29/02/2024 às 13:35 até 01/03/2024 às 13:35, por ordem de partida. Rondas de 1 000 voos a cada ~30 min. Labels no dia seguinte |
| `smoke` | 16 | 48 | – | Smoke test pós-deploy (#76) |

Fonte: `summary.json` (`deployment.by_mode`) e `live_rounds.csv`.

## 2. Evidência de deployment

- **Disponibilidade:** desde as 04:45 UTC (o início do histórico do Prometheus), o `/classify` só respondeu com status 200.
  - Os 104 pedidos que o Prometheus contou estão todos no registo de predições. Os 2 registados a mais são smoke tests feitos no instante de um reinício, antes da recolha seguinte.
  - O contentor reiniciou 16 vezes nesse período (deploys e smoke tests), com 15 a 30 s em baixo de cada vez: ~7 min no total (29 amostras de 15 s com `up = 0`).
  - Nenhuma ronda live coincidiu com um reinício.
- **Rondas live não recebidas:** as janelas de partida das rondas live são contínuas, exceto em três falhas (18:00–18:50, 20:50–22:44 e 06:00–06:44; `gap_to_next_round_min`). Nas duas falhas posteriores às 04:45, não chegou nenhum pedido live à API e ela estava disponível, por isso a ronda não foi enviada pelo leaderboard.
- **Cadência do sandbox:** o sandbox não chegou a cada 5 min: faltam 114 das 193 janelas, a maioria com a API disponível (por exemplo, das 15:02 às 15:52). Só 6 coincidem com um reinício, e para essas o nosso lado não permite saber se o leaderboard tentou enviar. A tabela do Sandbox no leaderboard mostra se houve falhas.
- **Reprodutibilidade:** cada predição live foi recalculada a partir do modelo no Registry, pelo mesmo caminho do `/classify`. A v9 e a v20 reproduzem **100%** das 4 000 predições que registaram (`scripts/rescore_versions.py logged`).
- **Sandbox como teste de regressão:** em 107 pedidos com os mesmos voos, **nenhum** voo mudou de predição dentro da mesma versão. O macro-F1 do sandbox é, por isso, um valor fixo por versão (secção 4).
- **Labels:**
  - 6 das 16 rondas live têm label. A ronda das 02:02 nunca recebeu labels, e as rondas a partir das 07:02 ainda não tinham labels às 22:11.
  - Chegaram também 10 entregas (10 000 voos) sem predição correspondente. Foram recebidas às 01:32, antes da primeira predição live registada, por isso correspondem a rondas anteriores ao início do registo.
- **Versões servidas:** a v9 até à ronda das 03:32. A v20 foi registada às 03:42 e serviu a partir da ronda das 04:02, sem perder nenhuma ronda.

**Capturas do leaderboard** (por adicionar ao relatório; guardar em `docs/figures/leaderboard/`):
- `screenshot_position.png`: a posição da equipa no leaderboard;
- `screenshot_sandbox.png`: a tabela do Sandbox.

## 3. Macro-F1 live ao longo do tempo

![Macro-F1 live por ronda](figures/leaderboard/live_rounds.png)

| Partidas (29/02) | Versão servida | Macro-F1 | Baseline | `on_time` real | `on_time` previsto |
|---|---|---|---|---|---|
| 13:35–14:30 | v9 | 0,328 | 0,304 | 83,9% | 51,3% |
| 15:25–16:18 | v9 | 0,309 | 0,298 | 80,9% | 38,1% |
| 16:18–17:10 | v9 | 0,307 | 0,293 | 78,2% | 33,1% |
| 17:10–18:00 | v20 | 0,266 | 0,296 | 80,0% | 26,9% |
| 18:50–19:45 | v20 | 0,261 | 0,288 | 76,1% | 20,0% |
| 19:45–20:50 | v20 | 0,251 | 0,291 | 77,6% | 19,5% |

Fonte: `live_rounds.csv`.

A troca de v9 para v20 coincide com a queda do macro-F1 live, mas as duas coisas estão misturadas: a v20 serviu partidas mais tardias, com mais atrasos. A figura separa os dois efeitos, porque recalcula **todas as versões nos mesmos voos** de cada ronda. A v20 fica abaixo da v9 em todas as rondas, e o macro-F1 da v9 e da v20 desce ao longo da tarde (a v30 oscila). O modelo servido prevê cada vez mais atrasos: `on_time` previsto em 20% dos voos contra 78% reais na última ronda.

## 4. Comparação das versões nos mesmos voos

![Versões nos mesmos voos](figures/leaderboard/same_flights.png)

| | v9 | v20 (champion) | v30 (staging) | Baseline |
|---|---|---|---|---|
| Live, 6 000 voos | 0,302 [0,290; 0,314] | 0,270 [0,259; 0,281] | 0,294 [0,282; 0,305] | 0,295 |
| Sandbox, 1 000 voos | 0,332 [0,300; 0,366] | 0,293 [0,269; 0,318] | 0,248 [0,221; 0,275] | 0,319 |
| Teste jul–dez 2023, 3,46 M voos | 0,385 | **0,393** | 0,384 | 0,298 |
| 2024 inteiro, 6,97 M voos | 0,375 | **0,387** | 0,376 | 0,295 |

Fonte: `same_flights.csv` (IC 95% bootstrap sobre os voos) e `pooled_periods.csv`.

O script reproduz exatamente o `test_f1_macro` que o MLflow guardou para cada versão (0,3850, 0,3927 e 0,3841). Isso confirma que a repontuação usa os mesmos dados e o mesmo modelo.

Diferenças emparelhadas nos voos live (`paired_differences.csv`): v9 − v20 = +0,032 [0,022; 0,043] e v30 − v20 = +0,024 [0,014; 0,034]. São significativas **para estes voos**, mas o intervalo só mede a variação entre voos de uma mesma tarde, e não entre dias. Em 2024 a ordem inverte-se: a v20 é a melhor e a mais estável. Só fica abaixo do baseline em 2,5% dos dias de 2024, contra 12% da v9 e 11% da v30 (`daily.csv`). O quality gate (#70), que decide no teste de 6 meses, escolheu bem.

## 5. Drift ou degradação?

![Macro-F1 diário da v20](figures/leaderboard/daily_macro_f1.png)

A v20 foi aplicada a **todos** os voos do BTS de jul/2023 a dez/2024 (`daily.csv`):

- **Sem degradação ao longo do tempo:**
  - média diária de 0,377 no teste e de 0,371 em 2024;
  - agregado de 0,393 no teste e de 0,387 em 2024.
  - O que varia é a sazonalidade: o macro-F1 diário sobe nos dias com mais atrasos (correlação de −0,65 com a percentagem de voos `on_time`), por exemplo no verão de 2024.
- **Os dias do leaderboard são normais:** o dia completo de 29/02 dá 0,353, e 26% dos dias de teste ficam abaixo disso. O dia 31/01 (sandbox) dá 0,338.
- **O valor live baixo vem da janela, não do modelo:**

![Valor live entre os dias de teste](figures/leaderboard/live_window_check.png)

Num dia de teste, só com as partidas entre 13:35 e 20:50, o macro-F1 da v20 vale 0,316 ± 0,058 (p5 = 0,209; p95 = 0,395). O valor live, 0,271, tem 17% dos dias de teste abaixo (`live_window_check.csv`). Para o sandbox (20:45–23:59), o valor de 0,296 tem 25% abaixo (`sandbox_window_check.csv`). Há duas razões para o valor ser mais baixo do que o do teste completo (0,393):
1. **Janela pequena:** com poucos voos de cada classe de atraso, o F1 das classes raras oscila muito, e o macro-F1 de uma janela é em média mais baixo do que o macro-F1 agregado de 6 meses (0,377 por dia contra 0,393 agregado).
2. **Horário:** as rondas com label são de tarde e noite, quando os atrasos se acumulam.

**Drift das entradas:** os avisos do job de drift (#72) nesta janela vêm da própria janela:
- `DAY_OF_WEEK` tem um PSI alto porque o live cobre apenas 2 dias da semana. Num replay de 24 h isto é inevitável, e o job só é informativo com janelas de 7 dias ou mais.
- `TAIL_NUM` tem 5,4% de matrículas nunca vistas, um aviso ligeiro, esperado um ano depois dos dados de treino.

**Conclusão:** com os dados disponíveis não há evidência de concept drift nem de degradação do modelo. O desempenho live está dentro da variação normal entre dias para aquele horário. O problema a atacar é o desempenho base, que fica perto do baseline em janelas pequenas, e não uma deriva.

## Limitações

- O live com label cobre **6 rondas de uma só tarde** (29/02/2024, 13:35–20:50). Com isto não se consegue medir uma tendência no tempo.
- O sandbox são sempre os mesmos 1 000 voos noturnos, com 92% `on_time`. Serve como teste de regressão, mas não como amostra representativa.
- Os intervalos de confiança refletem a amostragem de voos dentro da janela, e não a variação entre dias. Essa variação está na secção 5.
- A repontuação só cobre modelos cuja entrada são os campos do pedido. O modelo com features de outros voos (#132) ainda não estava no Registry.

## Como reproduzir

1. **Cópia do registo de predições:** seguir o [README_VM.md, secção 6](../README_VM.md).
2. **Versões nos mesmos voos live e sandbox:**
   ```bash
   python -m scripts.rescore_versions logged --db predictions_export.db \
       --model v9=models:/flight-delay-classifier/9 --model v20=models:/flight-delay-classifier/20 \
       --model v30=models:/flight-delay-classifier/30 --out reports/evidence/logged_rescored.csv
   ```
3. **Versões em todos os voos de jul/2023 a dez/2024**, com a mesma seleção de linhas e o mesmo alvo do treino:
   ```bash
   python -m scripts.rescore_versions raw --csv data/raw/bts/2023/2023_0[7-9].csv \
       data/raw/bts/2023/2023_1[0-2].csv data/raw/bts/2024/*.csv \
       --model v9=... --model v20=... --model v30=... --out reports/evidence/raw_rescored.parquet
   ```
4. **Tabelas e figuras:**
   ```bash
   python -m scripts.leaderboard_evidence --db predictions_export.db \
       --logged reports/evidence/logged_rescored.csv --raw reports/evidence/raw_rescored.parquet \
       --out docs/evidence --figures docs/figures/leaderboard
   ```

O passo 3 percorre 10 M voos e precisa de vários GB de RAM. A VM tem pouca memória livre, por isso deve correr num computador local, com uma cópia dos ficheiros e dos modelos.
