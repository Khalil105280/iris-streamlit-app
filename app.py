git bra import streamlit as st
import numpy as np
import joblib
from pathlib import Path
from streamlit import runtime

MODEL_PATH = Path(r"C:\TP01\models\iris_model.joblib")

@st.cache_resource
def load_model():
    if not MODEL_PATH.is_file():
        raise FileNotFoundError(f"Modèle introuvable : {MODEL_PATH}")

    return joblib.load(MODEL_PATH)


def main():
    if not runtime.exists():
        raise SystemExit(
            "Cette application doit être lancée avec : "
            "streamlit run C:\\app\\app.py"
        )

    model = load_model()

    st.title("Prédiction Iris")
    st.write("Saisissez les caractéristiques de la fleur.")

    sepal_length = st.number_input(
        "Longueur du sépale (cm)",
        min_value=4.3,
        max_value=7.9,
        value=5.1,
    )

    sepal_width = st.number_input(
        "Largeur du sépale (cm)",
        min_value=2.0,
        max_value=4.4,
        value=3.5,
    )

    petal_length = st.number_input(
        "Longueur du pétale (cm)",
        min_value=1.0,
        max_value=6.9,
        value=1.4,
    )

    petal_width = st.number_input(
        "Largeur du pétale (cm)",
        min_value=0.1,
        max_value=2.5,
        value=0.2,
    )

    if st.button("Prédire"):
        features = np.array(
            [[sepal_length, sepal_width, petal_length, petal_width]]
        )
        prediction = model.predict(features)[0]

        classes = {
            0: "Setosa",
            1: "Versicolor",
            2: "Virginica",
        }

        st.success(
            f"Espèce prédite : {classes.get(prediction, prediction)}"
        )


if __name__ == "__main__":
    main()
