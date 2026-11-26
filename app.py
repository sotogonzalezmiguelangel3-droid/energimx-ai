import streamlit as st
import pandas as pd
import joblib
from groq import Groq

# ==========================================================
# EnergiMX AI - Sistema Predictivo de Consumo Eléctrico
# Proyecto Final - ISOF
# ==========================================================

# 1. Configuración de la página
st.set_page_config(
    page_title="EnergiMX AI",
    page_icon="⚡",
    layout="wide"
)

# 2. Cargar modelo entrenado
@st.cache_resource
def cargar_modelo():
    return joblib.load("modelo_energia.pkl")


@st.cache_data
def cargar_datos():
    df = pd.read_csv("consumo_electrico.csv")
    df["fecha"] = pd.to_datetime(df["fecha"])
    df = df.dropna()
    return df.sort_values("fecha").reset_index(drop=True)


modelo = cargar_modelo()
df = cargar_datos()

columna_consumo = "consumo_final_electricidad_gwh"

# 3. Encabezado
st.title("⚡ EnergiMX AI")
st.subheader("Sistema Predictivo de Consumo Eléctrico en México")

st.write(
    "Plataforma inteligente que combina datos históricos, "
    "Machine Learning e inteligencia artificial generativa "
    "para analizar el consumo eléctrico nacional."
)

st.caption(
    "Fuente: datos.gob.mx | Periodo histórico: 2016-2025"
)

st.divider()

# 4. Indicadores generales
st.subheader("📊 Indicadores energéticos nacionales")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Registros históricos",
    len(df)
)

col2.metric(
    "Consumo promedio mensual",
    f"{df[columna_consumo].mean():,.2f} GWh"
)

col3.metric(
    "Consumo máximo",
    f"{df[columna_consumo].max():,.2f} GWh"
)

col4.metric(
    "Accuracy del modelo",
    "81.82%"
)

# 5. Gráficas históricas
st.subheader("📈 Análisis histórico del consumo eléctrico")

tab1, tab2, tab3 = st.tabs([
    "Evolución mensual",
    "Consumo anual",
    "Comportamiento estacional"
])

with tab1:
    st.line_chart(
        df.set_index("fecha")[columna_consumo],
        color="#38BDF8"
    )

with tab2:
    datos_anuales = df.copy()
    datos_anuales["anio"] = datos_anuales["fecha"].dt.year

    consumo_anual = datos_anuales.groupby(
        "anio"
    )[columna_consumo].sum()

    st.bar_chart(
        consumo_anual,
        color="#22C55E"
    )

with tab3:
    datos_mensuales = df.copy()
    datos_mensuales["mes"] = datos_mensuales["fecha"].dt.month

    consumo_mensual = datos_mensuales.groupby(
        "mes"
    )[columna_consumo].mean()

    st.bar_chart(
        consumo_mensual,
        color="#F59E0B"
    )

st.divider()

# 6. Panel lateral
st.sidebar.title("⚡ EnergiMX AI")
st.sidebar.header("Configuración predictiva")

meses = {
    1: "Enero",
    2: "Febrero",
    3: "Marzo",
    4: "Abril",
    5: "Mayo",
    6: "Junio",
    7: "Julio",
    8: "Agosto",
    9: "Septiembre",
    10: "Octubre",
    11: "Noviembre",
    12: "Diciembre"
}

fecha_minima = df["fecha"].min() + pd.DateOffset(months=12)
fecha_maxima = df["fecha"].max() + pd.DateOffset(months=1)

fechas_disponibles = pd.date_range(
    fecha_minima,
    fecha_maxima,
    freq="MS"
)

anios = sorted(set(fechas_disponibles.year))

anio = st.sidebar.selectbox(
    "Año de evaluación",
    anios,
    index=len(anios) - 1
)

meses_disponibles = [
    fecha.month
    for fecha in fechas_disponibles
    if fecha.year == anio
]

mes = st.sidebar.selectbox(
    "Mes de evaluación",
    meses_disponibles,
    format_func=lambda m: meses[m]
)

fecha_objetivo = pd.Timestamp(
    year=int(anio),
    month=int(mes),
    day=1
)

trimestre = (mes - 1) // 3 + 1

# 7. Obtener información histórica
historial = df.set_index("fecha")[columna_consumo]

try:
    consumo_anterior = float(
        historial.loc[
            fecha_objetivo - pd.DateOffset(months=1)
        ]
    )

    consumo_anio_anterior = float(
        historial.loc[
            fecha_objetivo - pd.DateOffset(months=12)
        ]
    )

    promedio_3_meses = sum(
        float(historial.loc[
            fecha_objetivo - pd.DateOffset(months=i)
        ])
        for i in range(1, 4)
    ) / 3

except KeyError:
    st.error(
        "No existe suficiente historial para "
        "realizar esta predicción."
    )
    st.stop()

st.sidebar.divider()
st.sidebar.subheader("Datos históricos utilizados")

st.sidebar.metric(
    "Mes anterior",
    f"{consumo_anterior:,.2f} GWh"
)

st.sidebar.metric(
    "Mismo mes hace un año",
    f"{consumo_anio_anterior:,.2f} GWh"
)

st.sidebar.metric(
    "Promedio de 3 meses",
    f"{promedio_3_meses:,.2f} GWh"
)

st.sidebar.caption(
    f"Trimestre seleccionado: {trimestre}"
)

# 8. Panel de predicción
st.subheader("🧠 Predicción inteligente")

st.write(
    f"Periodo seleccionado: **{meses[mes]} de {anio}**"
)

if fecha_objetivo in historial.index:
    st.info(
        "Evaluación de un periodo histórico. "
        "El modelo utiliza únicamente las variables "
        "históricas anteriores al mes seleccionado. "
        "Algunos periodos pertenecen al entrenamiento."
    )
else:
    st.info(
        "Predicción del siguiente mes disponible "
        "a partir de los registros históricos."
    )

if st.button(
    "⚡ Generar predicción energética",
    type="primary",
    use_container_width=True
):

    # Las mismas seis variables utilizadas al entrenar
    datos_entrada = pd.DataFrame([{
        "anio": anio,
        "mes": mes,
        "trimestre": trimestre,
        "consumo_anterior": consumo_anterior,
        "consumo_anio_anterior": consumo_anio_anterior,
        "promedio_3_meses": promedio_3_meses
    }])

    prediccion = int(
        modelo.predict(datos_entrada)[0]
    )

    probabilidades = modelo.predict_proba(
        datos_entrada
    )[0]

    indice = list(modelo.classes_).index(prediccion)

    confianza = probabilidades[indice] * 100
    ordenadas = sorted(probabilidades, reverse=True)
    margen = (ordenadas[0] - ordenadas[1]) * 100
    incertidumbre = confianza < 60 or margen < 10

    estados = {
        0: "CONSUMO BAJO",
        1: "CONSUMO MODERADO",
        2: "CONSUMO ELEVADO"
    }

    diagnostico = estados[prediccion]

    st.subheader("📋 Diagnóstico energético")

    if prediccion == 0:
        st.success(
            f"🟢 {diagnostico} | "
            f"Probabilidad del modelo: {confianza:.2f}%"
        )

    elif prediccion == 1:
        st.warning(
            f"🟡 {diagnostico} | "
            f"Probabilidad del modelo: {confianza:.2f}%"
        )

    else:
        st.error(
            f"🔴 {diagnostico} | "
            f"Probabilidad del modelo: {confianza:.2f}%"
        )

    if incertidumbre:
        st.warning(
            "⚠️ Predicción con incertidumbre elevada. "
            f"Margen entre las dos categorías principales: {margen:.2f} puntos porcentuales."
        )
    st.caption("Las probabilidades del modelo no están calibradas. "
               "Los umbrales de incertidumbre son criterios académicos.")

    # 9. Probabilidades por categoría
    st.subheader("📊 Distribución de probabilidades")

    for clase, probabilidad in zip(
        modelo.classes_,
        probabilidades
    ):
        st.write(
            f"**{estados[int(clase)]}** "
            f"— {probabilidad * 100:.2f}%"
        )
        st.progress(float(probabilidad))

    # Comparar con el dato real si existe
    if fecha_objetivo in historial.index:
        consumo_real = float(
            historial.loc[fecha_objetivo]
        )

        if consumo_real < 22000:
            estado_real = 0
        elif consumo_real < 26000:
            estado_real = 1
        else:
            estado_real = 2

        st.metric(
            "Consumo real registrado",
            f"{consumo_real:,.2f} GWh"
        )

        if prediccion == estado_real:
            st.success(
                "La clasificación coincide con "
                "el consumo histórico real."
            )
        else:
            st.warning(
                f"Clasificación real: "
                f"{estados[estado_real]}"
            )

    st.divider()

    # 10. Inteligencia artificial generativa
    st.subheader("🤖 Asesor energético inteligente")

    distribucion = "; ".join(
        f"{estados[int(c)]}: {p * 100:.2f}%"
        for c, p in zip(modelo.classes_, probabilidades)
    )

    prompt_sistema = """
    Eres un especialista en análisis energético,
    eficiencia eléctrica y desarrollo sostenible
    en México.

    Responde exclusivamente en español y Markdown.

    Utiliza los datos proporcionados sin inventar
    estadísticas, costos o mediciones.

    Los niveles de consumo son categorías académicas,
    no alertas oficiales del sistema eléctrico.

    No confundas consumo elevado con una emergencia
    eléctrica ni con una falla de infraestructura.

    REGLAS OBLIGATORIAS:
    El modelo clasifica, no estima una cantidad exacta de GWh.
    No inventes el consumo del periodo evaluado ni lo presentes como observado.
    No calcules variaciones del periodo evaluado: no se proporciona su valor real.
    No repitas cifras ni umbrales en el informe: el dashboard ya los muestra.
    No atribuyas resultados a políticas, clima, economía o generación renovable
    sin evidencia. Distingue consumo de generación eléctrica.
    Si la incertidumbre indicada es elevada, reconoce que la clasificación
    es provisional y considera las dos categorías más probables.
    Presenta los beneficios como potenciales, no garantizados.
    No inventes metas numéricas, costos, ahorros ni estadísticas.
    Propón acciones concretas y cómo evaluar su impacto.
    """

    prompt_usuario = f"""
    Un modelo Random Forest analizó el consumo
    eléctrico nacional de México.

    Periodo: {meses[mes]} de {anio}
    Trimestre: {trimestre}

    Consumo del mes anterior:
    {consumo_anterior:.2f} GWh

    Consumo del mismo mes del año anterior:
    {consumo_anio_anterior:.2f} GWh

    Promedio de los tres meses anteriores:
    {promedio_3_meses:.2f} GWh

    Clasificación predictiva: {diagnostico}
    Probabilidad del modelo: {confianza:.2f}%
    Distribución: {distribucion}
    Margen: {margen:.2f} puntos porcentuales.
    Incertidumbre elevada: {"Sí" if incertidumbre else "No"}.
    Consumo exacto del periodo evaluado: no proporcionado.

    Categorías del proyecto:
    - Bajo: menos de 22000 GWh.
    - Moderado: desde 22000 hasta menos de 26000 GWh.
    - Elevado: 26000 GWh o más.

    Genera un informe con:

    ## 1. Diagnóstico energético
    Explica el resultado del modelo.

    ## 2. Posibles factores asociados
    Describe factores estacionales y económicos
    como hipótesis, no como causas confirmadas.

    ## 3. Plan de eficiencia energética
    Propón tres acciones concretas.

    ## 4. Impacto social y ambiental
    Explica cómo las recomendaciones podrían
    beneficiar a la población y al medio ambiente.

    ## 5. Conclusión estratégica
    Presenta una recomendación final breve.
    """

    with st.spinner(
        "Generando informe energético con IA..."
    ):

        try:
            api_key = st.secrets["GROQ_API_KEY"]

            client = Groq(
                api_key=api_key,
                timeout=30.0
            )

            modelos_activos = [
                m.id
                for m in client.models.list().data
                if not any(
                    palabra in m.id.lower()
                    for palabra in [
                        "whisper",
                        "guard",
                        "tts",
                        "playai",
                        "embed",
                        "moderation"
                    ]
                )
            ]

            if not modelos_activos:
                raise ValueError(
                    "No hay modelos disponibles."
                )

            # Priorizar modelos conocidos de conversación
            modelos_ordenados = sorted(
                modelos_activos,
                key=lambda m: (
                    0 if "llama" in m.lower()
                    else 1 if "gpt-oss" in m.lower()
                    else 2 if "qwen" in m.lower()
                    else 3
                )
            )

            respuesta = None
            modelo_utilizado = None

            # Intentar otro modelo si el primero falla
            for modelo_groq in modelos_ordenados[:3]:

                try:
                    completion = (
                        client.chat.completions.create(
                            model=modelo_groq,
                            messages=[
                                {
                                    "role": "system",
                                    "content": prompt_sistema
                                },
                                {
                                    "role": "user",
                                    "content": prompt_usuario
                                }
                            ],
                            temperature=0.1,
                            max_tokens=2048
                        )
                    )

                    contenido = (
                        completion.choices[0].message.content
                    )

                    if contenido:
                        respuesta = contenido
                        modelo_utilizado = modelo_groq
                        break

                except Exception:
                    continue

            if respuesta is None:
                raise RuntimeError(
                    "No se pudo generar el informe."
                )

            st.caption(
                f"⚡ Modelo generativo: {modelo_utilizado}"
            )

            st.markdown(respuesta)

        except Exception:
            st.warning(
                "La asesoría generativa no está "
                "disponible temporalmente. "
                "La predicción de Machine Learning "
                "continúa funcionando."
            )

# 11. Información del proyecto
st.divider()

with st.expander("ℹ️ Información técnica del proyecto"):

    st.markdown("""
    **Modelo predictivo:** RandomForestClassifier

    **Árboles de decisión:** 300

    **Registros originales:** 120

    **Registros utilizables:** 108

    **Registros de entrenamiento:** 86

    **Registros de evaluación:** 22

    **Accuracy:** 81.82%

    **Variables de entrada:**

    - Año.
    - Mes.
    - Trimestre.
    - Consumo del mes anterior.
    - Consumo del mismo mes del año anterior.
    - Promedio de los tres meses anteriores.

    **Tecnologías:**

    - Python.
    - Pandas.
    - Scikit-learn.
    - Joblib.
    - Streamlit.
    - Groq API.
    """)

    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True
    )

st.caption(
    "EnergiMX AI | Proyecto académico ISOF | "
    "Datos públicos del Gobierno de México."
)

st.caption(
    "Prototipo educativo. No sustituye pronósticos "
    "oficiales ni decisiones de operación eléctrica."
)
