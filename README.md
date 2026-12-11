# LAIA2026
Project for the course of Advanced Artificial Intelligence Laboratory

# Project Organization
# Project Structure

```text
flight-delay-prediction/
│
├── .github/
│   └── workflows/
│       ├── ci.yml                    # Pipeline de Continuous Integration: testes automáticos e validação do código
│       └── cd.yml                    # Pipeline de Continuous Deployment: automatização do deployment
│
├── data/
│   ├── raw/                          # Dados originais sem alterações, provenientes da fonte inicial
│   ├── processed/                    # Dados após limpeza e transformação para treino do modelo
│   └── external/                     # Dados externos utilizados para enriquecer o dataset
│
├── notebooks/
│   ├── 01_eda.ipynb                  # Análise exploratória dos dados, estatísticas e visualizações
│   ├── 02_feature_engineering.ipynb  # Testes e desenvolvimento de novas features
│   └── 03_model_experiments.ipynb    # Experiências com modelos, métricas e hiperparâmetros
│
├── src/
│   │
│   ├── data/
│   │   ├── load_data.py               # Carregamento dos dados a partir das fontes disponíveis
│   │   ├── validate_data.py           # Validação de estrutura, tipos, missing values e regras de qualidade
│   │   ├── clean_data.py              # Limpeza dos dados e tratamento de inconsistências
│   │   ├── feature_engineering.py     # Criação e transformação das variáveis utilizadas pelo modelo
│   │   ├── previous_leg_features.py   # Voo anterior do mesmo avião (atraso, rotação, folga) – ver docs/features.md
│   │   ├── origin_delay_features.py   # Atrasos das chegadas recentes ao aeroporto de origem – ver docs/features.md
│   │   └── preprocessing_pipeline.py  # Pipeline completo de pré-processamento reutilizado no treino e produção
│   │
│   ├── models/
│   │   ├── neural_network.py          # Definição da arquitetura da rede neuronal
│   │   ├── train.py                   # Processo de treino e criação do modelo
│   │   ├── evaluate.py                # Avaliação do modelo através das métricas definidas
│   │   └── predict.py                 # Inferência utilizando novos dados de entrada
│   │
│   ├── api/
│   │   ├── main.py                    # API para disponibilizar o modelo em produção
│   │   └── schemas.py                 # Definição dos formatos de entrada e saída da API
│   │
│   ├── monitoring/
│   │   ├── drift.py                   # Drift das features de entrada (PSI/KS/qui-quadrado, categorias novas)
│   │   ├── drift_job.py               # Job de drift sobre o registo de pedidos `live` (relatório, histórico, métricas Prometheus)
│   │   └── drift_reference.json       # Distribuições do treino usadas como referência (gerado por `drift reference`)
│   │
│   └── utils/
│       ├── config.py                  # Gestão de configurações globais do projeto
│       └── logger.py                  # Configuração de logs para monitorização e debugging
│
├── tests/
│   ├── test_data.py                   # Testes relacionados com validação e processamento dos dados
│   ├── test_pipeline.py                # Testes do pipeline de transformação dos dados
│   └── test_model.py                  # Testes relacionados com o modelo treinado
│
├── models/
│   ├── model.keras                    # Modelo de rede neuronal treinado
│   ├── preprocessing.pkl              # Pipeline de pré-processamento serializado
│   └── metadata.json                  # Informação sobre versão, métricas e parâmetros do modelo
│
├── docker/
│   └── Dockerfile                     # Definição do ambiente Docker para execução do projeto
│
├── monitoring/
│   ├── data_drift.py                  # Deteção de alterações na distribuição dos dados em produção
│   └── performance_monitoring.py      # Monitorização do desempenho do modelo após deployment
│
├── mlruns/                            # Histórico de experiências e métricas geradas pelo MLflow
│
├── configs/
│   ├── config.yaml                    # Configurações do projeto, hiperparâmetros e caminhos
│   └── models.yaml                    # Modelos disponíveis e hiperparâmetros (todos treinados em cada execução)
│
├── docker-compose.yml                 # Configuração de múltiplos serviços Docker
├── requirements.txt                   # Dependências Python necessárias para executar o projeto
├── requirements-notebooks.txt         # Dependências extra para executar os notebooks (EDA, SHAP)
├── Makefile                           # Automatização de comandos frequentes (train, test, deploy)
├── .gitignore                         # Ficheiros e pastas excluídos do controlo de versão
└── README.md                          # Documentação principal do projeto
```