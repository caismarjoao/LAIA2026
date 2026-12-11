# Monitorização por subgrupos (Issue #71)

O relatório de desempenho (`src/monitoring/performance.py`) dá o macro-F1 global
das predições `live`. Uma média global pode esconder uma companhia ou um aeroporto
em que o modelo piorou muito. O job `src/monitoring/subgroups.py` calcula o
mesmo macro-F1 por **companhia** (`OP_UNIQUE_CARRIER`) e por **aeroporto de
origem** (`ORIGIN_AIRPORT_ID`) e sinaliza os grupos que pioraram mais do que o
resto.

## Regra

Para cada grupo `g` com pelo menos 200 voos com label na janela:

```
degradação local = (ref_g − live_g) − (ref_global − live_global)
```

- `ref_g` / `ref_global`: macro-F1 do campeão na validação (as 3 classes,
  `zero_division=0`), guardado em `src/monitoring/subgroup_reference.json`;
- `live_g` / `live_global`: macro-F1 na janela do relatório de desempenho
  (24 h até à última predição com label, `mode=live` por omissão).

| degradação local | estado  | valor da métrica |
|------------------|---------|------------------|
| < 0,10           | `ok`    | 0                |
| ≥ 0,10           | `warn`  | 1                |
| ≥ 0,15           | `alert` | 2                |

**Porquê subtrair a queda global.** Um dia mau (meteorologia, um feriado) baixa o
macro-F1 de todos os grupos ao mesmo tempo. Isso já é visível no relatório de
desempenho e não é um problema de um subgrupo. A subtração faz com que só um grupo
que cai *mais do que os outros* seja sinalizado.

Exemplo ilustrativo: o global passa de 0,40 para 0,36 (queda de 0,04) e uma
companhia passa de 0,42 para 0,25 (queda de 0,17). A degradação local é
0,17 − 0,04 = 0,13, ou seja, `warn`. Se a companhia tivesse caído 0,05, como o
global, a degradação seria 0,01 (`ok`).

Os grupos com menos de 200 voos com label não são avaliados, porque o ruído
domina (ver a calibração), e são contados em
`flight_delay_subgroup_insufficient_groups{kind}`. Um grupo que não existe na
referência (por exemplo, um aeroporto novo) é comparado com a referência global
(`reference_source = "overall"` no relatório).

## Calibração dos limiares

Script: `scripts/calibrate_subgroup_thresholds.py`.

- **Modelo:** a config de produção (`configs/models.yaml`, HistGradientBoosting),
  treinada antes de 2023-07-01 com 20 % do treino.
- **Referência:** julho a setembro de 2023 (grupos com ≥ 1000 voos).
- **Janelas:** cada dia de outubro a dezembro de 2023, um período diferente da
  referência, como em produção.
- **Subamostragem:** cada grupo-dia é reduzido a `n` voos com label (3 sorteios),
  porque não se sabe quantos voos com label haverá por dia em produção.
- **Medida:** a degradação local *sem degradação real*. Qualquer valor alto é,
  portanto, um alarme falso.

| grupo    | n    | grupo-dias | desvio padrão | P95   | P99   | alarmes ≥0,05 | alarmes ≥0,10 | alarmes ≥0,15 |
|----------|------|-----------:|------:|------:|------:|------:|------:|------:|
| carrier  | 100  | 1362 | 0,065 | 0,105 | 0,141 | 21,8 % | 6,1 % | 0,7 % |
| carrier  | 200  | 1349 | 0,058 | 0,095 | 0,135 | 18,6 % | 4,1 % | 0,5 % |
| carrier  | 500  | 1137 | 0,051 | 0,085 | 0,116 | 15,2 % | 2,8 % | 0,3 % |
| carrier  | 1000 |  460 | 0,036 | 0,056 | 0,075 |  6,9 % | 0,1 % | 0,0 % |
| origin   | 100  | 4399 | 0,061 | 0,089 | 0,119 | 19,9 % | 2,8 % | 0,1 % |
| origin   | 200  | 2716 | 0,050 | 0,077 | 0,110 | 14,3 % | 1,7 % | 0,1 % |
| origin   | 500  |  658 | 0,044 | 0,079 | 0,111 | 15,3 % | 1,9 % | 0,2 % |
| origin   | 1000 |   12 | 0,033 | 0,049 | 0,051 |  2,8 % | 0,0 % | 0,0 % |

("alarmes ≥x" = fração dos grupo-dias com degradação local ≥ x. Com n = 2000 só
há companhias, com valores próximos dos de n = 1000.)

**Decisão.**

- **Mínimo de 200 voos:** abaixo disso o desvio padrão passa de 0,06 e o P99 de
  0,14. Com 15 companhias e dezenas de aeroportos avaliados por dia, isso daria
  vários avisos falsos por dia.
- **`warn` 0,10:** fica perto do P95 com n = 200. Dá cerca de 4 % de grupo-dias
  em aviso por ruído nas companhias e 2 % nos aeroportos. É um aviso para olhar,
  não para agir; a regra do Prometheus só dispara se se mantiver durante 1 h.
- **`alert` 0,15:** fica acima do P99 com n ≥ 200. A taxa de alarmes falsos é
  ≤ 0,5 %.
- Com volumes maiores (n ≥ 1000) o ruído desce para cerca de 0,035. Os mesmos
  limiares ficam, por isso, mais conservadores. Se o volume live for alto, podem
  ser baixados com base nesta tabela.
- Exigir dois dias seguidos acima do limiar ajuda pouco, porque a degradação
  local de um grupo tem correlação de 0,4 a 0,6 de um dia para o outro.

## Saídas

`python -m src.monitoring.subgroups run` escreve em `reports/subgroups/`:

- `subgroups_report.json`: estado global, limiares e todos os grupos, do pior
  para o melhor;
- `subgroups.csv`: uma linha por grupo avaliado;
- `subgroups_history.csv`: acrescenta as linhas de cada execução (série temporal);
- `subgroups.prom`: métricas `flight_delay_subgroup_*`, servidas por
  `python -m src.monitoring.subgroups serve` (porta 9109). Na VM, o exportador
  de monitorização (`src/monitoring/exporter.py`, porta 9108) corre este job de
  hora a hora e escreve as saídas em `/app/logs/subgroups`.

Métricas por grupo (labels `kind`, `group`): `status`, `macro_f1`,
`local_degradation` e `labelled_flights`. Regras de alerta:
`deploy/monitoring/prometheus/rules/subgroups.yml` (notificadas no Discord, ver
`README_VM.md`, secção 8.6).

## Referência

`python -m src.monitoring.subgroups reference` carrega o campeão do MLflow, recria
o split temporal e guarda o macro-F1 global e por grupo na validação (grupos com
≥ 1000 voos), com o nome, a versão e o run do modelo.

**A referência incluída no repositório é provisória.** Foi gerada com um modelo
local com a mesma config, não com o campeão registado (`model.source` no JSON).
Tem de ser regenerada com o campeão na VM sempre que o campeão mudar. Caso
contrário, a comparação mede a diferença entre modelos e não a degradação.

## Limitações

- A calibração usa um modelo local e dados de 2023. O ruído do campeão em produção
  pode ser diferente. Convém repetir a calibração quando houver algumas semanas de
  dados live.
- O volume de voos live com label por grupo e por dia é desconhecido. Se for
  inferior a 200 para a maioria dos grupos, quase nada será avaliado. Nesse caso,
  alargar a janela (`--window-hours`) é preferível a baixar o mínimo.
- Só se monitorizam companhias e aeroportos de origem. O destino ou a hora do dia
  podem ser acrescentados em `SUBGROUPS`, mas precisariam da sua própria
  calibração.
