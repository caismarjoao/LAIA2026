# Features

**Dados de entrada (#57):** o pré-processamento lê só as pastas de `dataset.years` (2022–2023; 2024+ é a fonte do lookup, #61) e só as colunas de `source.columns` em [`bts_flights_config.yaml`](../configs/datasets/bts_flights_config.yaml), que traduz os nomes dos ficheiros PREZIP do BTS (`FlightDate`, `Reporting_Airline`, ...) para os nomes usados no pipeline e na API (`FL_DATE`, `OP_UNIQUE_CARRIER`, ...). Ficheiros que já usam estes nomes são lidos como estão. Com os ficheiros PREZIP, 2022–2023 dá os mesmos 13,3M voos depois da limpeza.

**Lookup (#61):** na inferência, estas features saem de `src/inference/lookup.py`, que aplica as mesmas funções ao download 2024+ guardado em Parquet (um diretório por `FL_DATE`). Ver [`README_VM.md`](../README_VM.md#9-lookup-de-voos-anteriores-61).

Features calculadas a partir de **outros voos** (no pré-processamento, depois de remover cancelados/desviados). Todas usam o mesmo **momento da previsão**: `cutoff = CRS_DEP_TIME − lead_minutes`, definido uma única vez em `prediction.lead_minutes` ([`bts_flights_config.yaml`](../configs/datasets/bts_flights_config.yaml)) – **30 min** (meia hora antes da partida programada, a hora do embarque). O pedido do leaderboard não define um "agora" (#89), por isso o corte fica entre os 60 min conservadores e o limite otimista de 0 (à hora da partida). As medições abaixo foram feitas com 60. `ARR_DELAY` só é usado para voos que **já aterraram antes do cutoff** e é sempre removido antes de gravar o Parquet (`remove_after_features`).

## Avião: voo anterior do mesmo `TAIL_NUM` (Issue #55)

Código: [`src/data/previous_leg_features.py`](../src/data/previous_leg_features.py) · calculado no pré-processamento (`previous_leg` em [`bts_flights_config.yaml`](../configs/datasets/bts_flights_config.yaml)).

**Voo anterior** = o voo imediatamente anterior do mesmo `TAIL_NUM` (por partida programada) **cujo `DEST` é o `ORIGIN` do voo atual**, até `max_gap_hours` (24 h) antes. Voos cancelados/desviados são removidos antes (o avião não fez essa perna).

| Coluna | Definição (minutos) |
|---|---|
| `PREV_SCHED_TURNAROUND` | partida programada atual − chegada **programada** do voo anterior |
| `PREV_ARR_DELAY` | atraso de chegada do voo anterior (status 1) ou o mínimo já conhecido (status 2) |
| `PREV_GROUND_SLACK` | `PREV_SCHED_TURNAROUND − PREV_ARR_DELAY` = tempo real em terra antes da partida |
| `PREV_LEG_STATUS` | 0 sem voo anterior utilizável · 1 já aterrou · 2 ainda não aterrou (ou desconhecido) |

### Regras anti-leakage
- **Momento da previsão** (`cutoff`) = `CRS_DEP_TIME − lead_minutes` (ver topo). A função não tem valor por defeito para que treino e inferência (#61) usem obrigatoriamente o mesmo.
- O resultado do voo anterior só é usado se a **chegada real for anterior ao `cutoff`** (status 1).
- Se ainda não aterrou (status 2), só se sabe que o atraso é **pelo menos** `cutoff − chegada programada` → é esse limite inferior que se usa, nunca o valor real.
- O resultado do **próprio voo nunca é usado**; `ARR_DELAY` é removido antes de gravar o Parquet (`remove_after_features`).
- `TAIL_NUM` nulo/vazio, cadeia quebrada (voo anterior noutro aeroporto) ou intervalo > 24 h → status 0, valores em falta.

### Fusos horários
A chegada do voo anterior e a partida atual acontecem **no mesmo aeroporto**, logo ambas estão na mesma hora local e comparam-se diretamente. A data da chegada programada (voos que passam a meia-noite) é corrigida com `CRS_ELAPSED_TIME`. Os voos de cada avião são ordenados pela hora local de partida, com Guam e Saipan um dia atrás, porque estão do outro lado da linha de data (ver [Prova automática](#prova-automática-anti-leakage-issue-68)).

### Evidência (2022–2023, 13,3M voos)
- Em 98,1% dos casos o voo anterior aterra mesmo na origem do voo atual; status: 91,5% (1) · 4,5% (2) · 4,0% (0).
- Taxa de atraso (≥15 min) por `PREV_GROUND_SLACK`: ≤0 min **98,9%** · 0–15 **85,5%** · 15–30 **51,6%** · 30–60 15,9% · >60 ~10–13% (média 20,8%).
- `python -m src.models.compare_features` (HistGradientBoosting, treino < 2023-07, teste H2 2023, MLflow `flight_delay_features`):

| Previsão feita | macro-F1 base | + voo anterior | Ganho |
|---|---|---|---|
| à hora programada (`lead_minutes: 0`) – limite superior otimista | 0.385 | 0.577 | +0.193 |
| **30 min antes (`30`) – valor usado** | 0.385 | por medir | entre os dois |
| 1 h antes (`60`) – valor anterior | 0.385 | 0.458 | +0.072 |
| 3 h antes (`180`) | 0.384 | 0.417 | +0.033 |

O ganho depende muito do momento da previsão: o valor de `lead_minutes` tem de corresponder ao momento em que o leaderboard pede as previsões (#89). Com `lead 0` a previsão é feita à hora da partida, quando "o avião ainda não chegou" já é praticamente o atraso a acontecer (98,9% atrasam) – só é legítimo se a previsão for mesmo feita nesse instante, por isso não é o valor de referência.

### Inferência
A API não recebe estas colunas: calcula-as com o lookup (#61, #67) a partir do download BTS, com a mesma função `add_previous_leg_features` e o mesmo `lead_minutes` (ver [Inferência com o lookup](#inferência-com-o-lookup-issue-67)). Só entram em produção quando um modelo treinado com elas for promovido.


## Aeroporto de origem: chegadas recentes (Issue #54)

Código: [`src/data/origin_delay_features.py`](../src/data/origin_delay_features.py) · `origin_delays` na config.

Para cada voo, as **chegadas ao seu `ORIGIN` que já aterraram** na janela `[cutoff − window_hours, cutoff)` (**2 h**):

| Coluna | Definição |
|---|---|
| `ORIGIN_ARR_COUNT` | nº de chegadas na janela (**0 = sem dados** → as outras colunas ficam em falta) |
| `ORIGIN_ARR_DELAY_MEAN` | média de `ARR_DELAY` (min) |
| `ORIGIN_ARR_DELAY_MAX` | máximo de `ARR_DELAY` (min) |
| `ORIGIN_ARR_DELAYED_SHARE` | % com `ARR_DELAY ≥ 15` min |

### Decisões
- **Chegadas, não partidas:** o download BTS antigo não tinha `DEP_DELAY`/`DEP_TIME`, por isso não se sabia quando as outras partidas saíram realmente. O download do #57 (ficheiros PREZIP) já as tem: `DEP_TIME`, `DEP_DELAY`, `TAXI_OUT` e `LATE_AIRCRAFT_DELAY` são lidas (`source.columns`) e, tal como `ARR_DELAY`, removidas antes de gravar (`remove_after_features`). A versão com partidas está [mais abaixo](#aeroporto-de-origem-partidas-recentes-issue-54-versão-com-partidas).
- **Anti-leakage:** só chegadas com hora **real** de aterragem antes do cutoff (uma chegada atrasada que ainda não aterrou é ignorada); o próprio voo parte de `ORIGIN`, por isso nunca é uma dessas chegadas.
- **Fusos horários:** a aterragem em `ORIGIN` e a partida de `ORIGIN` são horas locais do mesmo aeroporto → comparam-se diretamente (não é preciso converter para UTC).
- **Sem chegadas na janela** (12% dos voos, sobretudo de madrugada): `ORIGIN_ARR_COUNT = 0` funciona como indicador; o imputer trata os valores em falta.
- Vetorizado por aeroporto (pesquisa binária + somas acumuladas; máximo por *sparse table*): +7 s no pré-processamento de 13,3M voos.

### Evidência (2022–2023, `lead_minutes: 60`)
- Taxa de atraso do voo por % de chegadas atrasadas na origem: ≤10% → 15,0% · 10–20% → 21,7% · 20–30% → 29,1% · 30–50% → 36,4% · >50% → **44,2%** (média 20,8%).
- `python -m src.models.compare_features` (HistGradientBoosting, treino < 2023-07, teste H2 2023):

| Features | macro-F1 | Ganho |
|---|---|---|
| base | 0.385 | – |
| + origem (#54) | 0.410 | +0.026 |
| + avião (#55) | 0.459 | +0.073 |
| **+ avião + origem** | **0.474** | **+0.089** |

A origem acrescenta +0.016 por cima do avião: as duas features são complementares.

### Inferência
Tal como o #55, calculada pela API com o lookup (#61, #67), com a mesma função e o mesmo `lead_minutes`.


## Aeroporto de origem: partidas recentes (Issue #54, versão com partidas)

Código: `add_origin_departure_features` em [`src/data/origin_delay_features.py`](../src/data/origin_delay_features.py) · `origin_departures` na config. Só possível com o download do #57, que tem `DEP_DELAY` e `TAXI_OUT`.

Para cada voo, as **outras partidas do seu `ORIGIN` que já descolaram** na janela `[cutoff − window_hours, cutoff)` (**2 h**):

| Coluna | Definição |
|---|---|
| `ORIGIN_DEP_COUNT` | nº de partidas na janela (**0 = sem dados** → as outras colunas ficam em falta) |
| `ORIGIN_DEP_DELAY_MEAN` | média de `DEP_DELAY` (min) |
| `ORIGIN_DEP_DELAY_MAX` | máximo de `DEP_DELAY` (min) |
| `ORIGIN_DEP_DELAYED_SHARE` | % com `DEP_DELAY ≥ 15` min |
| `ORIGIN_TAXI_OUT_MEAN` | média de `TAXI_OUT` (min): congestionamento em pista |

### Regras anti-leakage
- **Descolagem, não saída da porta:** uma partida só conta quando já **descolou** antes do cutoff (`partida programada + DEP_DELAY + TAXI_OUT`), porque só aí se conhecem o `DEP_DELAY` **e** o `TAXI_OUT`. Um avião que já saiu da porta mas ainda está a rolar é ignorado.
- **O próprio voo é excluído explicitamente:** ao contrário das chegadas, também parte de `ORIGIN`. Só entraria na própria janela se descolasse antes do seu cutoff (por exemplo, `lead_minutes: 0` e saída antecipada), mas a regra não depende disso.
- `DEP_DELAY`/`TAXI_OUT` só vêm de **outros** voos e são removidos antes de gravar o Parquet (`remove_after_features`). Os voos a prever (API) não os têm: recebem as features na mesma.
- **Fusos horários e meia-noite:** tudo é hora local do mesmo aeroporto; o atraso é somado à data e hora programadas, por isso uma descolagem depois da meia-noite cai no dia certo.
- Testes: exemplos à mão, o resultado do próprio voo e de voos posteriores nunca muda as features, e comparação com um cálculo voo a voo (força bruta) em dados aleatórios.

### Evidência (2022–2023, `lead_minutes: 60`)
- Sem partidas na janela: 10,4% dos voos (mediana: 26 partidas).
- Taxa de atraso do voo por % de partidas atrasadas na origem: ≤10% → 14,3% · 10–20% → 19,7% · 20–30% → 26,3% · 30–50% → 34,8% · >50% → **50,2%** (média 20,8%).
- Por `TAXI_OUT` médio na origem: ≤15 min → 18,5% · 15–20 → 21,3% · 20–25 → 25,0% · 25–30 → 31,8% · >30 → **50,9%**.
- Correlação com a % de chegadas atrasadas: 0,62 – medem quase o mesmo (atraso no aeroporto).
- `python -m src.models.compare_features` (HistGradientBoosting, treino < 2023-07 (20%), teste H2 2023):

| Features | macro-F1 base | com as features | Ganho |
|---|---|---|---|
| + chegadas (#54) | 0.384 | 0.411 | +0.027 |
| + partidas | 0.384 | 0.408 | +0.024 |
| + chegadas + partidas | 0.384 | 0.415 | +0.031 |
| + avião + chegadas | 0.384 | 0.475 | +0.091 |
| **+ avião + chegadas + partidas** | 0.384 | **0.478** | **+0.094** |

Sozinhas, as partidas valem quase o mesmo que as chegadas, mas acrescentam pouco por cima delas (+0.004) e por cima de avião + chegadas (**+0.003**; recall da classe 1 0.387 → 0.399). Medem sobretudo o mesmo atraso no aeroporto. O ganho está acima do ruído entre execuções (macro-F1 base 0.3836–0.3842), mas é marginal: só compensa juntá-las ao modelo de produção se o lookup (#61) as puder calcular sem custo extra.

### Inferência
Como as outras features de outros voos, calculada pela API com o lookup (#61, #67), com a mesma função e o mesmo `lead_minutes`.

## Prova automática anti-leakage (Issue #68)

[`tests/data_preprocessing/test_anti_leakage.py`](../tests/data_preprocessing/test_anti_leakage.py) corre na CI com a configuração de produção, através de `add_other_flight_features`. É o mesmo caminho do treino e do lookup (#61).

- **Rede sintética com horas reais em UTC:** 2000 voos de 200 aviões, com fusos de UTC−11 a UTC+10 (Guam e Saipan, do outro lado da linha de data) e muitos voos a passar a meia-noite. Os voos são escritos como no BTS: hora local, sem fuso. Um oráculo, que não reutiliza o código de horas do projeto, sabe quando cada voo aterrou ou descolou de facto.
- **O futuro nunca muda uma feature:** para vários instantes T, todos os resultados (`ARR_DELAY`, `DEP_DELAY`, `TAXI_OUT`) que acontecem depois de T são alterados, e as features de **todos** os voos com cutoff ≤ T têm de ficar iguais (cerca de 9 000 verificações por rede). Para 40 voos sorteados, o próprio resultado também é alterado, incluindo uma partida antes do próprio cutoff.
- **Controlo:** alterar resultados já conhecidos muda as features das três famílias, por isso o teste não passa por não verificar nada.
- **Casos de fuso:**
  - HNL 15:10 → GUM 19:00 aterra no dia **seguinte**;
  - GUM 08:05 → HNL 19:15 aterra no dia **anterior**;
  - um horário inconsistente (`CRS_ELAPSED_TIME` errado, implica 12 h de diferença entre fusos vizinhos) nunca é usado.
- **Período de avaliação:** `dataset.years` só tem anos anteriores a 2024, e `load_dataset` (usado pelo treino, pelo tuning e pelas comparações) **recusa** qualquer voo com `FL_DATE` ≥ 2024-01-01.

**Bug encontrado e corrigido.** A data de chegada assumia sempre menos de 12 h de diferença entre fusos. Entre Guam/Saipan (UTC+10) e o resto dos EUA são cerca de 20 h:

- HNL→GUM ficava a aterrar um dia **antes** da realidade. As partidas de GUM desse dia podiam ver um atraso que só acontecia no dia seguinte: **leak**.
- GUM→HNL ficava um dia **depois**, e as partidas de HNL viam chegadas antigas no dia errado.
- A ordenação pela hora local separava os voos de um avião que passa por Guam.

Os testes gerais falham com o código anterior nas três redes e passam com a correção (`src/data/flight_times.py`):

- um dia a mais ou a menos nas rotas que cruzam a linha de data;
- ordenação dos voos de cada avião com Guam e Saipan um dia atrás;
- chegada desconhecida (nunca usada) quando o horário implica mais de 10 h de diferença.

Impacto nos dados de 2022–2023:

- mudam as features de **12 844 voos (0,10 %)**: 12 789 em HNL, GUM e nas ligações seguintes dos mesmos aviões, e 55 partidas de DEN que deixam de contar uma chegada CYS→DEN com horário inconsistente;
- na maior parte o código antigo **perdia** informação: 1 763 voos passam a ter voo anterior (estado 0 → 1);
- o leak não chegou a acontecer nestes dados, porque os horários da United não põem partidas de GUM na janela e o limite de 24 h descartava esses voos;
- teria acontecido com outros horários, ou no lookup sobre 2024–2026.

## Voos do leaderboard no download e regra do lookup (Issue #89)

As regras do leaderboard proíbem consultar os resultados reais dos voos avaliados, e o código de inferência pode ser inspecionado na defesa. As features de outros voos leem resultados reais do download BTS, por isso é preciso saber se os voos que o leaderboard envia estão nesse download.

### Evidência

`src/inference/eval_flights.py` procura cada voo registado no `/classify` (por modo) no store do lookup, pela chave `(FL_DATE, companhia, nº de voo, ORIGIN, CRS_DEP_TIME)`. Resultado com o registo de predições da VM (exportado a 11/12/2026) e o store de 2024-01-01 → 2026-09-30:

| Tráfego | Voos | Datas dos voos | Encontrados no download |
|---|---|---|---|
| `sandbox` | 1 000 | 2024-01-31 (a mesma amostra, repetida) | **100%** |
| `live` | 16 000 | 2024-02-29 e 2024-03-01 | **100%** |
| `smoke` (#76) | 3 | 2026-01-15 (voos sintéticos) | 0% |

Os voos `live` **não são atuais**: o leaderboard repete o ano de 2024 em tempo simulado. Envia blocos de 1 000 voos por ordem de partida (cerca de 1 h de partidas por bloco), a cada 30–90 min, e as labels chegam depois do último voo do dia. Ou seja, os dois tráfegos estão no download.

```bash
python -m src.inference.eval_flights --db predictions_export.db --store data/lookup --out eval_flights.json
```

Com os voos no download, as duas regras do lookup dão isto (pedido `live` real de 2024-03-01, partidas 12:43–13:35, % de voos com valor):

| Feature | `previous_days` | `same_day` |
|---|---|---|
| voo anterior do avião | 12% | 98% |
| chegadas recentes à origem | 5% | 98% |
| partidas recentes da origem | 2% | 97% |

Com `previous_days` as features ficam quase vazias (e os poucos valores são enviesados: só aparecem voos do dia anterior com atrasos enormes).

### Decisão

1. **O professor autorizou, na defesa do projeto, usar os voos anteriores ao voo a prever.** O lookup usa `history: same_day` (`configs/datasets/bts_flights_config.yaml`), a mesma regra das features do treino:
   - só resultados conhecidos antes do corte `CRS_DEP_TIME − lead_minutes` (30 min), calculado **voo a voo** (o pedido do leaderboard não define um "agora");
   - **nunca o próprio voo**: a sua linha do download é retirada do histórico (só o horário programado é usado, nunca o resultado);
   - os outros voos do mesmo pedido também não contribuem com resultados: partem todos depois do corte uns dos outros (blocos de ~1 h de partidas).
2. A regra é a mesma no treino (2022–2023) e na inferência, com as mesmas funções (ver a secção seguinte).
3. `previous_days` continua disponível (`LOOKUP_HISTORY=previous_days` no contentor), mas não é usado.

## Inferência com o lookup (Issue #67)

Quando o modelo servido tem features de outros voos (`feature_names_in_`), a API calcula-as em cada `/classify` a partir dos 8 campos do pedido; o cliente nunca as pode enviar (o schema descarta-as).

- **Store na VM:** `~/lookup/store`, montado só de leitura no contentor. O workflow Train constrói-o com `python -m src.inference.lookup refresh` (mesma imagem, código e config do treino), a partir de `~/data/raw/bts/2024..2026`. Só reconstrói se os ficheiros ou os parâmetros mudarem (~1–2 min; senão ~segundos), e troca o store com dois `rename`, sem a API ler um store a meio.
- **Sem dados na janela:** as contagens e `PREV_LEG_STATUS` ficam a 0 e as restantes features ficam `NaN`, como nos dados de treino processados, e o pipeline do modelo imputa a **mediana** do treino, exatamente como no treino. A API não usa as médias do `fallback.json`, que seriam outro valor.
- **Arranque:** se o modelo usa estas features e não há store, a API **não arranca** (o health check do deploy falha e o CD faz rollback). Um modelo sem estas features nunca abre o store.
- **Observabilidade:** `/health` mostra a regra e as datas do store; `lookup_duration_seconds` e `lookup_missing_days_total` (dias pedidos fora do store, por exemplo se o leaderboard passar de setembro de 2026) no `/metrics`; o registo de predições guarda os valores calculados em `features_json`.

### Prova: igual ao treino em pedidos reais

Para cada pedido real registado na VM, compara-se o que a API calcula com o que o pré-processamento do treino (`add_other_flight_features`) calcula para os mesmos voos, nos mesmos dados (os voos do pedido sem resultado):

| Pedidos | Voos | Diferentes |
|---|---|---|
| `live` (16 pedidos) | 16 000 | **0** |
| `sandbox` (2 pedidos) | 2 000 | **0** |

Com o código do #61 eram 91 voos diferentes (e todos os voos sem dados ficavam com a média). A comparação encontrou três problemas, corrigidos e com testes (`tests/test_lookup.py`):

| Problema | Voos afetados (16 000 `live`) | Correção |
|---|---|---|
| O mesmo avião duas vezes no pedido: o voo anterior, também no pedido, não tinha hora de chegada programada | 83 | os voos do pedido usam o horário programado da sua linha no store (nunca o resultado) |
| Linha de data (#68): um voo para GUM/SPN pode ter data local de dois dias antes; um voo de GUM/SPN, a data do dia seguinte | 1 + 7 (partidas de GUM e de HNL) | lê também esses dias, só para voos de/para GUM e SPN |
| Janelas sem dados preenchidas com as médias de 2022–23 em vez da mediana do pipeline | todos os voos sem dados | a API passa `NaN` e o pipeline imputa como no treino |

O `train_model` treina com estas features por omissão (`TRAIN_FEATURE_GROUPS`, os três grupos): `build_pipeline` recebe as 12 numéricas e `PREV_LEG_STATUS` como categórica, com os mesmos tipos que a API lhes dá (`FEATURE_DTYPES` do lookup). O modelo de produção passa a usá-las quando uma versão treinada com elas for promovida; no quality gate, o champion anterior recebe só as colunas com que foi treinado, por isso a comparação é feita nos mesmos voos.
