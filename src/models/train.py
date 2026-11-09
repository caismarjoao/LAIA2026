import pandas as pd
from pathlib import Path
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# Importar o teu preprocessor brilhante do Issue #4
from src.data.clean_data import preprocessor, numeric_features, low_card_categorical, high_card_categorical

# Percentagem do conjunto de treino usada para treinar o modelo (o teste fica sempre completo)
TRAIN_FRACTION = 0.2

def main():
    project_root = Path.cwd()
    data_path = project_root / "data" / "processed" / "bts.parquet"
    model_dir = project_root / "models"
    
    # Criar pasta models se não existir
    model_dir.mkdir(parents=True, exist_ok=True)

    print("1. A carregar os dados pré-processados...")
    # Ler só as colunas usadas e reduzir os tipos antes de ordenar (o sort cria uma cópia)
    features = numeric_features + low_card_categorical + high_card_categorical
    df = pd.read_parquet(data_path, columns=features + ['DELAY_CLASS'])
    # Os IDs têm de ser inteiros: o converter_para_texto transformaria float em "10135.0"
    df = df.astype({
        **{col: 'float32' for col in numeric_features},
        'ORIGIN_AIRPORT_ID': 'int32',
        'DEST_AIRPORT_ID': 'int32',
        'DELAY_CLASS': 'int8',
    })

    # 2. Garantir que a ordem é cronológica para o Split Temporal
    print("2. A ordenar dados temporalmente...")
    df = df.sort_values(by=['YEAR', 'MONTH', 'DAY_OF_MONTH', 'CRS_DEP_TIME'])

    # Definir X e y (Usando a coluna 'DELAY_CLASS' criada na fase de engenharia de features)
    X = df[features]
    y = df['DELAY_CLASS']

    # 3. Train/Test Split (Temporal)
    # shuffle=False garante que o Teste são os voos mais recentes no tempo
    print("3. A dividir os dados em Treino e Teste (80/20)...")
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, shuffle=False)
    inicio_teste = X_test.iloc[0]
    print(f"   -> Teste a partir de {int(inicio_teste['DAY_OF_MONTH'])}/{int(inicio_teste['MONTH'])}/{int(inicio_teste['YEAR'])}")

    # Amostra aleatória só depois do split: mantém todos os meses no treino e não toca no teste
    total_treino = len(X_train)
    X_train = X_train.sample(frac=TRAIN_FRACTION, random_state=42)
    y_train = y_train.loc[X_train.index]

    # Libertar memória antes do treino
    del df, X, y
    print(f"   -> Treino: {len(X_train)} voos ({TRAIN_FRACTION:.0%} de {total_treino}) | Teste: {len(X_test)} voos")

    # 4. Criar o Pipeline Final (Preprocessor + Modelo)
    print("4. A inicializar o Random Forest Baseline...")
    rf_model = RandomForestClassifier(
        n_estimators=50,       # Leve e rápido
        max_depth=10,          # Evita overfitting
        random_state=42,
        n_jobs=-1,             # Usa todos os cores do teu processador
        class_weight='balanced'# Lida com o desequilíbrio (mais voos a horas do que atrasados)
    )

    # Junta a limpeza de dados e o modelo matemático num único objeto!
    pipeline = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', rf_model)
    ])

    # 5. Treinar o Modelo
    print("5. A treinar o modelo (isto pode demorar alguns minutos)...")
    pipeline.fit(X_train, y_train)

    # 6. Avaliar o Modelo
    print("6. A avaliar o modelo nos dados de Teste (Futuro)...")
    y_pred = pipeline.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    print(f"\n--- Resultados do Baseline ---")
    print(f"Accuracy: {acc:.2%}")
    print("\nRelatório Detalhado:")
    print(classification_report(y_test, y_pred))

    # 7. Exportar o modelo para a API (Membro 4)
    model_path = model_dir / "baseline_model.pkl"
    print(f"\n7. A guardar o modelo final em: {model_path}")
    joblib.dump(pipeline, model_path)
    print("Sucesso! O teu pipeline está pronto para Produção.")

if __name__ == "__main__":
    main()