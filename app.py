
import streamlit as st
import pandas as pd
import joblib

# Configuración de la aplicación
st.set_page_config(
    page_title="Segmentación de clientes",
    page_icon="📊",
    layout="centered"
)

# Cargar el modelo entrenado
elementos = joblib.load("modelo_segmentacion.pkl")

modelo = elementos["modelo"]
escalador = elementos["escalador"]
columnas_codificadas = elementos["columnas_codificadas"]
columnas_numericas = elementos["columnas_numericas"]

columnas_categoricas = [
    c for c in columnas_codificadas
    if c not in columnas_numericas
]

# Encabezado
st.title("📊 Segmentación de clientes")
st.write(
    "Ingresa las características de un cliente para "
    "identificar su segmento y obtener una recomendación "
    "de marketing."
)

st.divider()

# 1. Características generales
st.header("1. Características del cliente")

edad = st.number_input("Edad", 18, 100, 40)

educacion = st.selectbox(
    "Nivel educativo",
    ["Basic", "2n Cycle", "Graduation", "Master", "PhD"]
)

estado_civil = st.selectbox(
    "Estado civil",
    ["Single", "Together", "Married", "Divorced", "Widow"]
)

ingresos = st.number_input(
    "Ingresos anuales", min_value=0, value=40000, step=1000
)

hijos = st.number_input(
    "Número de hijos en casa", 0, 5, 1
)

recency = st.number_input(
    "Días desde la última compra", 0, 100, 30
)

# 2. Comportamiento de compra
st.header("2. Comportamiento de compra")

st.subheader("Gasto por categoría")

vinos = st.number_input("Gasto en vinos", min_value=0, value=100)
frutas = st.number_input("Gasto en frutas", min_value=0, value=20)
carnes = st.number_input("Gasto en carnes", min_value=0, value=100)
pescados = st.number_input("Gasto en pescados", min_value=0, value=20)
dulces = st.number_input("Gasto en dulces", min_value=0, value=20)
oro = st.number_input("Gasto en productos de oro", min_value=0, value=20)

st.subheader("Frecuencia de compra")

ofertas = st.number_input("Compras con descuento", min_value=0, value=2)
compras_web = st.number_input("Compras por internet", min_value=0, value=3)
compras_catalogo = st.number_input("Compras por catálogo", min_value=0, value=2)
compras_tienda = st.number_input("Compras en tienda", min_value=0, value=5)
visitas_web = st.number_input("Visitas mensuales al sitio web", min_value=0, value=5)

# 3. Identificación del segmento
if st.button("Identificar segmento", type="primary"):

    cliente = {
        "Edad": edad,
        "Education": educacion,
        "Marital_Status": estado_civil,
        "Income": ingresos,
        "Total_Hijos": hijos,
        "Recency": recency,
        "MntWines": vinos,
        "MntFruits": frutas,
        "MntMeatProducts": carnes,
        "MntFishProducts": pescados,
        "MntSweetProducts": dulces,
        "MntGoldProds": oro,
        "NumDealsPurchases": ofertas,
        "NumWebPurchases": compras_web,
        "NumCatalogPurchases": compras_catalogo,
        "NumStorePurchases": compras_tienda,
        "NumWebVisitsMonth": visitas_web
    }

    datos_nuevos = pd.DataFrame([cliente])

    # Codificar variables categóricas
    datos_nuevos = pd.get_dummies(
        datos_nuevos,
        columns=["Education", "Marital_Status"],
        dtype=int
    )

    # Igualar las columnas del entrenamiento
    datos_nuevos = datos_nuevos.reindex(
        columns=columnas_codificadas,
        fill_value=0
    )

    # Escalar variables numéricas
    datos_escalados = pd.DataFrame(index=datos_nuevos.index)

    datos_escalados[columnas_numericas] = escalador.transform(
        datos_nuevos[columnas_numericas]
    )

    datos_escalados[columnas_categoricas] = datos_nuevos[
        columnas_categoricas
    ]

    # Predecir el segmento
    segmento = int(modelo.predict(datos_escalados)[0])

    nombres = {
        0: "Clientes de bajo consumo",
        1: "Clientes de alto valor",
        2: "Clientes sensibles a promociones"
    }

    estrategias = {
        0: "Se recomienda incentivar la recompra mediante promociones, paquetes económicos y ofertas.",
        1: "Se recomienda implementar estrategias de fidelización, beneficios exclusivos y recomendaciones personalizadas.",
        2: "Se recomienda ofrecer promociones segmentadas, descuentos especiales y paquetes de productos."
    }

    # Mostrar resultados
    st.divider()
    st.header("3. Resultado de la segmentación")

    st.success(f"Segmento identificado: {segmento}")
    st.subheader(nombres[segmento])
    st.write(estrategias[segmento])
