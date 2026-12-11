import joblib
import streamlit as st


try:
    model = joblib.load(r"C:\TP01\models\iris_model.joblib")
    st.success("Modèle chargé")
except Exception as e:
    st.error(f"Erreur : {e}")

print(type(model))
print(model)