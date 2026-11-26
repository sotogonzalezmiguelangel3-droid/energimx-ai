import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# 1. Cargar datos oficiales
print("📂 Cargando consumo_electrico.csv...")

df = pd.read_csv("consumo_electrico.csv")

# 2. Limpiar y ordenar los datos
df["fecha"] = pd.to_datetime(df["fecha"], errors="coerce")

df["consumo_final_electricidad_gwh"] = pd.to_numeric(
    df["consumo_final_electricidad_gwh"],
    errors="coerce"
)

df = df.dropna()
df = df.sort_values("fecha").reset_index(drop=True)

print(f"✅ Registros originales: {len(df)}")

# 3. Ingeniería de características
df["anio"] = df["fecha"].dt.year
df["mes"] = df["fecha"].dt.month
df["trimestre"] = df["fecha"].dt.quarter

consumo = df["consumo_final_electricidad_gwh"]

df["consumo_anterior"] = consumo.shift(1)

df["consumo_anio_anterior"] = consumo.shift(12)

df["promedio_3_meses"] = (
    consumo.shift(1).rolling(3).mean()
)

# 4. Crear variable objetivo
def clasificar_consumo(valor):
    if valor < 22000:
        return 0
    elif valor < 26000:
        return 1
    else:
        return 2

df["nivel_consumo"] = consumo.apply(clasificar_consumo)

# Eliminar filas sin historial suficiente
df = df.dropna().reset_index(drop=True)

# 5. Definir variables de entrada y salida
columnas = [
    "anio",
    "mes",
    "trimestre",
    "consumo_anterior",
    "consumo_anio_anterior",
    "promedio_3_meses"
]

X = df[columnas]
y = df["nivel_consumo"]

print(f"✅ Registros utilizables: {len(df)}")
print(f"📊 Variables de entrada: {len(columnas)}")

# 6. División cronológica 80/20
corte = int(len(df) * 0.8)

X_train = X.iloc[:corte]
X_test = X.iloc[corte:]

y_train = y.iloc[:corte]
y_test = y.iloc[corte:]

print(f"📚 Registros de entrenamiento: {len(X_train)}")
print(f"🧪 Registros de prueba: {len(X_test)}")

# 7. Entrenar Random Forest
print("🧠 Entrenando RandomForestClassifier...")

modelo = RandomForestClassifier(
    n_estimators=300,
    random_state=42,
    class_weight="balanced"
)

modelo.fit(X_train, y_train)

# 8. Evaluar precisión
y_pred = modelo.predict(X_test)

precision = accuracy_score(y_test, y_pred)

print(f"🎯 Accuracy del modelo: {precision * 100:.2f}%")

print("\n📊 Reporte de clasificación:")

print(classification_report(
    y_test,
    y_pred,
    labels=[0, 1, 2],
    target_names=[
        "Consumo bajo",
        "Consumo moderado",
        "Consumo elevado"
    ],
    zero_division=0
))

if precision >= 0.80:
    print("✅ Requisito de precisión cumplido.")
else:
    print("⚠️ El modelo requiere optimización.")

# 9. Exportar modelo
joblib.dump(modelo, "modelo_energia.pkl")

print("✅ Modelo exportado correctamente.")
