# Features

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
- **Momento da previsão** (`cutoff`) = `CRS_DEP_TIME − lead_minutes`. **Por defeito 60 min** (conservador) até o #89 confirmar quando o leaderboard pede as previsões; a função não tem valor por defeito para que treino e inferência (#61) usem obrigatoriamente o mesmo.
- O resultado do voo anterior só é usado se a **chegada real for anterior ao `cutoff`** (status 1).
- Se ainda não aterrou (status 2), só se sabe que o atraso é **pelo menos** `cutoff − chegada programada` → é esse limite inferior que se usa, nunca o valor real.
- O resultado do **próprio voo nunca é usado**; `ARR_DELAY` é removido antes de gravar o Parquet (`remove_after_features`).
- `TAIL_NUM` nulo/vazio, cadeia quebrada (voo anterior noutro aeroporto) ou intervalo > 24 h → status 0, valores em falta.

### Fusos horários
A chegada do voo anterior e a partida atual acontecem **no mesmo aeroporto**, logo ambas estão na mesma hora local e comparam-se diretamente. A data da chegada programada (voos que passam a meia-noite) é corrigida com `CRS_ELAPSED_TIME`.

### Evidência (2022–2023, 13,3M voos)
- Em 98,1% dos casos o voo anterior aterra mesmo na origem do voo atual; status: 91,5% (1) · 4,5% (2) · 4,0% (0).
- Taxa de atraso (≥15 min) por `PREV_GROUND_SLACK`: ≤0 min **98,9%** · 0–15 **85,5%** · 15–30 **51,6%** · 30–60 15,9% · >60 ~10–13% (média 20,8%).
- `python -m src.models.compare_features` (HistGradientBoosting, treino < 2023-07, teste H2 2023, MLflow `flight_delay_features`):

| Previsão feita | macro-F1 base | + voo anterior | Ganho |
|---|---|---|---|
| à hora programada (`lead_minutes: 0`) – limite superior otimista | 0.385 | 0.577 | +0.193 |
| **1 h antes (`60`) – valor por defeito** | 0.385 | **0.458** | **+0.072** |
| 3 h antes (`180`) | 0.384 | 0.417 | +0.033 |

O ganho depende muito do momento da previsão: o valor de `lead_minutes` tem de corresponder ao momento em que o leaderboard pede as previsões (#89). Com `lead 0` a previsão é feita à hora da partida, quando "o avião ainda não chegou" já é praticamente o atraso a acontecer (98,9% atrasam) – só é legítimo se a previsão for mesmo feita nesse instante, por isso não é o valor de referência.

### Inferência
O modelo de produção **ainda não usa estas colunas**: a API não as recebe e precisa do serviço de lookup (#61) para as calcular a partir do download BTS, com a mesma função `add_previous_leg_features` e o mesmo `lead_minutes`.
