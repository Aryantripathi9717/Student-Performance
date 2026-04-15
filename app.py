import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="ML Dashboard",
    layout="wide",
    page_icon="📊"
)

# ---------------- CUSTOM UI ----------------
st.markdown("""
<style>
body {
    background-color: #0e1117;
}
.stMetric {
    background-color: #1f2937;
    padding: 12px;
    border-radius: 10px;
}
h1, h2, h3 {
    color: #00C9A7;
}
</style>
""", unsafe_allow_html=True)

# ---------------- SIDEBAR ----------------
st.sidebar.title("📂 Upload Dataset")

file = st.sidebar.file_uploader("Upload CSV or Excel", type=["csv", "xls", "xlsx"])

if file is not None:
    try:
        if file.name.endswith(".csv"):
            df = pd.read_csv(file)

        elif file.name.endswith(".xlsx"):
            df = pd.read_excel(file, engine="openpyxl")

        elif file.name.endswith(".xls"):
            df = pd.read_excel(file, engine="xlrd")

        else:
            st.error("Unsupported file format")
            st.stop()

    except Exception as e:
        st.error(f"Error loading file: {e}")
        st.stop()

else:
    st.warning("⚠️ Please upload a dataset")
    st.stop()
# ---------------- TITLE ----------------
st.title("🚀 ML Pipeline Dashboard")

# ---------------- TABS ----------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 EDA",
    "🛠 Cleaning",
    "🎯 Features",
    "🤖 Train",
    "📈 Results"
])

# ================= TAB 1 =================
with tab1:
    st.subheader("📊 Dataset Overview")

    col1, col2 = st.columns(2)

    with col1:
        st.dataframe(df.head())
        st.write("Shape:", df.shape)

    with col2:
        st.write("Summary")
        st.dataframe(df.describe())

    st.subheader("🔥 Correlation Heatmap")
    fig, ax = plt.subplots()
    sns.heatmap(df.select_dtypes(include='number').corr(), cmap="coolwarm", annot=True)
    st.pyplot(fig)

# ================= TAB 2 =================
with tab2:
    st.subheader("🛠 Data Cleaning")

    df_clean = df.copy()

    if st.checkbox("Remove Null Values"):
        df_clean.dropna(inplace=True)

    st.write("Shape:", df_clean.shape)

    # Zero Handling
    cols = st.multiselect("Select columns", df_clean.select_dtypes(include='number').columns)

    action = st.radio("Handle Zeros", ["Keep", "Remove Rows", "Replace Median"])

    if cols:
        if action == "Remove Rows":
            for col in cols:
                df_clean = df_clean[df_clean[col] != 0]

        elif action == "Replace Median":
            for col in cols:
                df_clean[col] = df_clean[col].replace(0, df_clean[col].median())

    # Outliers
    if st.checkbox("Remove Outliers (IQR)"):
        for col in df_clean.select_dtypes(include='number'):
            Q1 = df_clean[col].quantile(0.25)
            Q3 = df_clean[col].quantile(0.75)
            IQR = Q3 - Q1
            df_clean = df_clean[(df_clean[col] >= Q1 - 1.5*IQR) & (df_clean[col] <= Q3 + 1.5*IQR)]

    st.success("Cleaning Applied ✅")
    st.session_state["df_clean"] = df_clean

# ================= TAB 3 =================
with tab3:
    st.subheader("🎯 Feature Selection")

    df_fs = st.session_state.get("df_clean", df)

    numeric = df_fs.select_dtypes(include='number')

    target = st.selectbox("Target", numeric.columns)

    X = numeric.drop(columns=[target])
    y = numeric[target]

    method = st.radio("Method", ["All", "Variance", "Top K"])

    selected = X.columns.tolist()

    if method == "Variance":
        from sklearn.feature_selection import VarianceThreshold
        th = st.slider("Threshold", 0.0, 1.0, 0.01)
        sel = VarianceThreshold(th)
        sel.fit(X)
        selected = X.columns[sel.get_support()].tolist()

    elif method == "Top K":
        from sklearn.feature_selection import mutual_info_regression
        scores = mutual_info_regression(X, y)
        s = pd.Series(scores, index=X.columns).sort_values(ascending=False)
        k = st.slider("Top Features", 1, len(s), 5)
        selected = s.head(k).index.tolist()

    st.json(selected)

    st.session_state["X"] = X[selected]
    st.session_state["y"] = y

# ================= TAB 4 =================
with tab4:
    st.subheader("🤖 Train Model")

    model_name = st.selectbox("Model", ["Linear", "Ridge", "Lasso"])
    test_size = st.slider("Test Size", 10, 50, 20)

    if st.button("🚀 Train Model"):
        with st.spinner("Training..."):
            time.sleep(1)

            X = st.session_state.get("X")
            y = st.session_state.get("y")

            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=test_size/100, random_state=42
            )

            if model_name == "Linear":
                model = LinearRegression()
            elif model_name == "Ridge":
                model = Ridge()
            else:
                model = Lasso()

            model.fit(X_train, y_train)

            st.session_state["model"] = model
            st.session_state["X_test"] = X_test
            st.session_state["y_test"] = y_test

        st.success("✅ Model Trained!")
        st.balloons()

# ================= TAB 5 =================
with tab5:
    st.subheader("📈 Results")

    if "model" in st.session_state:
        model = st.session_state["model"]
        X_test = st.session_state["X_test"]
        y_test = st.session_state["y_test"]

        y_pred = model.predict(X_test)

        r2 = r2_score(y_test, y_pred)
        mse = mean_squared_error(y_test, y_pred)
        mae = mean_absolute_error(y_test, y_pred)

        col1, col2, col3 = st.columns(3)

        col1.metric("R2 Score", f"{r2:.2f}")
        col2.metric("MSE", f"{mse:.2f}")
        col3.metric("MAE", f"{mae:.2f}")

        st.subheader("📊 Prediction Graph")

        fig, ax = plt.subplots()
        ax.scatter(y_test, y_pred)
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        st.pyplot(fig)

    else:
        st.warning("⚠️ Train model first")