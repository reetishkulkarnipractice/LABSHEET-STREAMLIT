import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

model = joblib.load("model.pkl")

st.title("House Price Prediction Dashboard")
st.sidebar.header("User Input Features")

uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])

if uploaded_file is not None:
    data = pd.read_csv(uploaded_file)
    st.subheader("Uploaded Dataset")
    st.write(data.head())

    predictions = model.predict(data)
    data["Predicted Price"] = predictions

    st.subheader("Prediction Results")
    st.write(data.head())

    csv = data.to_csv(index=False).encode("utf-8")
    st.download_button("Download Predictions", csv, "predictions.csv", "text/csv")

else:
    crim = st.sidebar.slider("CRIM", 0.0, 100.0, 1.0)
    zn = st.sidebar.slider("ZN", 0.0, 100.0, 10.0)
    indus = st.sidebar.slider("INDUS", 0.0, 30.0, 5.0)
    chas = st.sidebar.slider("CHAS", 0, 1, 0)
    nox = st.sidebar.slider("NOX", 0.0, 1.0, 0.5)
    rm = st.sidebar.slider("RM", 1.0, 10.0, 6.0)
    age = st.sidebar.slider("AGE", 0.0, 100.0, 50.0)
    dis = st.sidebar.slider("DIS", 1.0, 15.0, 5.0)
    rad = st.sidebar.slider("RAD", 1, 25, 5)
    tax = st.sidebar.slider("TAX", 100, 800, 300)
    ptratio = st.sidebar.slider("PTRATIO", 10.0, 30.0, 15.0)
    b = st.sidebar.slider("B", 0.0, 400.0, 350.0)
    lstat = st.sidebar.slider("LSTAT", 0.0, 40.0, 10.0)

    input_data = pd.DataFrame({
        "crim": [crim], "zn": [zn], "indus": [indus], "chas": [chas],
        "nox": [nox], "rm": [rm], "age": [age], "dis": [dis],
        "rad": [rad], "tax": [tax], "ptratio": [ptratio], "b": [b],
        "lstat": [lstat]
    })

    prediction = model.predict(input_data)
    st.subheader("Predicted House Price")
    st.success(f"${prediction[0]:.2f}K")

    df = pd.read_csv("housing.csv")
    st.subheader("Dataset Overview")
    st.write(df.head())

    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.subheader("Price Distribution")
    fig2, ax2 = plt.subplots()
    ax2.hist(df["medv"], bins=20)
    st.pyplot(fig2)
