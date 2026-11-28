import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps

RAIZ = Path(__file__).resolve().parent
FICHEIRO_MODELO = RAIZ / "modelo" / "fruitcheck_efficientnetb0.keras"
FICHEIRO_CLASSES = RAIZ / "modelo" / "classes.json"
TAMANHO = 224
LIMIAR_CONFIANCA = 0.80

FRUTAS = {
    "Apple": "Maçã", "Banana": "Banana", "Bellpepper": "Pimento",
    "Carrot": "Cenoura", "Cucumber": "Pepino", "Grape": "Uva",
    "Mango": "Manga", "Orange": "Laranja", "Pomegranate": "Romã",
    "Potato": "Batata", "Strawberry": "Morango", "Tomato": "Tomate",
}
ESTADOS = {"Healthy": "saudável", "Rotten": "podre"}


def nome_legivel(classe):
    fruta, estado = classe.split("__")
    return f"{FRUTAS.get(fruta, fruta)} ({ESTADOS.get(estado, estado)})"


@st.cache_resource(show_spinner="A carregar o modelo...")
def carregar_modelo():
    modelo = tf.keras.models.load_model(FICHEIRO_MODELO, compile=False)
    classes = json.loads(FICHEIRO_CLASSES.read_text(encoding="utf-8"))
    return modelo, classes


def prever(modelo, imagem):
    imagem = ImageOps.exif_transpose(imagem).convert("RGB")
    matriz = tf.image.resize(np.asarray(imagem, dtype=np.float32), (TAMANHO, TAMANHO))
    saida = modelo(tf.expand_dims(matriz, 0), training=False)
    return saida.numpy()[0]


def mostrar_resultado(modelo, classes, imagem, titulo):
    probabilidades = prever(modelo, imagem)
    ordem = np.argsort(probabilidades)[::-1]
    melhor = int(ordem[0])
    confianca = float(probabilidades[melhor])

    st.subheader(titulo)
    col_imagem, col_resultado = st.columns(2)

    with col_imagem:
        st.image(imagem, use_container_width=True)

    with col_resultado:
        if confianca >= LIMIAR_CONFIANCA:
            st.markdown(f"### {nome_legivel(classes[melhor])}")
            st.write(f"Confiança: {confianca:.1%}")
            st.progress(confianca)
            st.write("Previsões com confiança abaixo de 80% são marcadas como não reconhecidas.")
        else:
            st.markdown("### Imagem não reconhecida com segurança")
            st.warning(
                "O modelo só conhece 12 frutas e legumes (saudáveis ou podres). "
                "Esta imagem pode não ser nenhum deles, ou estar pouco nítida."
            )
            st.write(
                f"Palpite menos improvável: {nome_legivel(classes[melhor])} "
                f"({confianca:.1%})"
            )
            

        top5 = pd.DataFrame({
            "Classe": [nome_legivel(classes[i]) for i in ordem[:5]],
            "Probabilidade (%)": [round(float(probabilidades[i]) * 100, 2) for i in ordem[:5]],
        })
        st.bar_chart(top5.set_index("Classe"))

    with st.expander("Probabilidades de todas as classes"):
        completo = pd.DataFrame({
            "Classe": [nome_legivel(classes[i]) for i in ordem],
            "Probabilidade (%)": [round(float(probabilidades[i]) * 100, 2) for i in ordem],
        })
        st.dataframe(completo, hide_index=True, use_container_width=True)

def main():
    st.set_page_config(page_title="FruitCheck", page_icon="🍎", layout="wide")
    st.title("FruitCheck")
    st.write("Classifica uma fruta ou legume e indica se está saudável ou podre.")

    modelo, classes = carregar_modelo()

    with st.sidebar:
        st.header("Sobre o modelo")
        st.write("EfficientNet-B0 pré-treinada (transfer learning) com uma rede densa otimizada.")
        st.write("F1-macro no conjunto de teste: 96,9%.")
        st.write(
            "O modelo só conhece 12 frutas e legumes, em dois estados. "
            "Qualquer outra imagem será classificada como uma destas 24 classes."
        )
        st.write("Previsões com confiança abaixo de 80% são marcadas como não reconhecidas.")

    separador_ficheiros, separador_camara = st.tabs(["Carregar imagens", "Usar a câmara"])

    with separador_ficheiros:
        ficheiros = st.file_uploader(
            "Escolhe uma ou mais imagens",
            type=["jpg", "jpeg", "png", "webp"],
            accept_multiple_files=True,
        )
        for ficheiro in ficheiros:
            mostrar_resultado(modelo, classes, Image.open(ficheiro), ficheiro.name)
            st.divider()

    with separador_camara:
        fotografia = st.camera_input("Tira uma fotografia")
        if fotografia is not None:
            mostrar_resultado(modelo, classes, Image.open(fotografia), "Fotografia da câmara")


if __name__ == "__main__":
    main()