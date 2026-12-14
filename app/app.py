
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modelo import predecir_lote

PUERTOS = {
    "S": "Southampton",
    "C": "Cherburgo",
    "Q": "Queenstown"
}


@st.cache_resource
def cargar_modelo():
    ruta = ROOT / "models" / "modelo_random_forest.joblib"
    return joblib.load(ruta)


def mostrar_resultado(resultado):
    prediccion = resultado["prediccion"].iloc[0]

    # Porcentaje ilustrativo: el modelo actual no calcula probabilidades.
    porcentaje = 85 if prediccion == "Sobrevive" else 15

    st.divider()

    if prediccion == "Sobrevive":
        st.success("El pasajero tiene una predicción favorable de supervivencia.")
    else:
        st.error("El modelo predice que el pasajero no sobreviviría.")

    st.subheader("Probabilidad estimada")

    fig, ax = plt.subplots(figsize=(3.5, 2.5))

    ax.pie(
        [porcentaje, 100 - porcentaje],
        labels=["Sobrevivir", "No sobrevivir"],
        autopct="%1.1f%%",
        startangle=90,
        colors=["#20A779", "#E5E7EB"],
        wedgeprops={"width": 0.38, "edgecolor": "white"},
        textprops={"fontsize": 9}
    )

    ax.set_title("Resultado de la predicción", fontsize=11)
    ax.axis("equal")

    st.pyplot(fig, use_container_width=False)
    plt.close(fig)

    st.caption(
        "Porcentaje ilustrativo, no es una probabilidad real calculada "
        "por el modelo."
    )


def pestana_individual(modelo):
    st.subheader("Predicción individual")
    st.write("Introduce los datos del pasajero.")

    col1, col2 = st.columns(2)

    with col1:
        sexo = st.selectbox(
            "Sexo",
            ["female", "male"],
            format_func=lambda x: "Mujer" if x == "female" else "Hombre"
        )

        edad = st.slider("Edad", 0, 80, 25)
        clase = st.selectbox("Clase del boleto", [1, 2, 3])

        hermanos = st.number_input(
            "Hermanos o cónyuges a bordo",
            min_value=0,
            max_value=10,
            value=0
        )

    with col2:
        padres = st.number_input(
            "Padres o hijos a bordo",
            min_value=0,
            max_value=10,
            value=0
        )

        tarifa = st.number_input(
            "Tarifa pagada",
            min_value=0.0,
            value=30.0
        )

        embarque = st.selectbox(
            "Puerto de embarque",
            ["S", "C", "Q"],
            format_func=lambda x: PUERTOS[x]
        )

    if st.button("Predecir supervivencia", use_container_width=True):
        pasajero = pd.DataFrame([{
            "pclass": clase,
            "sex": sexo,
            "age": edad,
            "sibsp": hermanos,
            "parch": padres,
            "fare": tarifa,
            "embarked": embarque
        }])

        try:
            resultado = predecir_lote(pasajero, modelo)
            mostrar_resultado(resultado)

        except Exception as e:
            st.error(f"Error al realizar la predicción: {e}")


def pestana_lote(modelo):
    st.subheader("Predicción por archivo CSV")
    st.write("Carga un archivo para analizar varios pasajeros.")

    archivo_base = ROOT / "data" / "pasajeros.csv"

    if archivo_base.exists():
        if st.button("Cargar ejemplo de pasajeros"):
            st.session_state["datos_lote"] = pd.read_csv(archivo_base)

    archivo = st.file_uploader(
        "Selecciona un archivo CSV",
        type=["csv"]
    )

    if archivo is not None:
        st.session_state["datos_lote"] = pd.read_csv(archivo)

    if "datos_lote" in st.session_state:
        datos = st.session_state["datos_lote"]

        st.write("Vista previa de los datos:")
        st.dataframe(datos.head(), use_container_width=True)

        if st.button("Predecir todos los pasajeros"):
            try:
                resultado = predecir_lote(datos, modelo)

                st.success("Predicciones completadas.")
                st.dataframe(resultado, use_container_width=True)

                porcentaje = (
                    resultado["prediccion"] == "Sobrevive"
                ).mean() * 100

                st.metric(
                    "Pasajeros clasificados como sobrevivientes",
                    f"{porcentaje:.1f}%"
                )

                csv = resultado.to_csv(index=False).encode("utf-8")

                st.download_button(
                    "Descargar resultados CSV",
                    data=csv,
                    file_name="predicciones_titanic.csv",
                    mime="text/csv"
                )

            except Exception as e:
                st.error(f"Error al procesar el archivo: {e}")


def main():
    st.set_page_config(
        page_title="Titanic | Predicción",
        page_icon="🚢",
        layout="centered"
    )

    st.title(" Predicción de supervivencia del Titanic")
    st.caption("Proyecto de Ciencia de Datos")

    modelo = cargar_modelo()

    pestana1, pestana2 = st.tabs([
        "👤 Un pasajero",
        "📂 Varios pasajeros (CSV)"
    ])

    with pestana1:
        pestana_individual(modelo)

    with pestana2:
        pestana_lote(modelo)


if __name__ == "__main__":
    main()
