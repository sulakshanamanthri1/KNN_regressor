import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error, r2_score

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="KNN Regressor App",
    layout="wide"
)

# ---------------- LOAD CSS ---------------- #

def load_css():
    with open("style.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

load_css()

# ---------------- TITLE ---------------- #

st.title("KNN Regressor using Cleaned Seaborn Dataset")

# ---------------- LOAD DATA ---------------- #

@st.cache_data
def load_data():
    df = pd.read_csv("data/cleaned_tips.csv")
    return df

df = load_data()

# ---------------- DATASET PREVIEW ---------------- #

st.subheader("Dataset Preview")

st.dataframe(df.head())

# ---------------- DATASET INFORMATION ---------------- #

st.subheader("Dataset Information")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

with col3:
    st.metric("Missing Values", int(df.isnull().sum().sum()))

# ---------------- COLUMN TYPES ---------------- #

st.subheader("Column Data Types")

st.dataframe(df.dtypes.astype(str))

# ---------------- EDA ---------------- #

st.subheader("Exploratory Data Analysis")

# ---------------- CORRELATION HEATMAP ---------------- #

st.write("### Correlation Heatmap")

fig1, ax1 = plt.subplots(figsize=(10, 6))

# Select only numeric columns

numeric_df = df.select_dtypes(include=np.number)

sns.heatmap(
    numeric_df.corr(),
    annot=True,
    cmap='coolwarm',
    ax=ax1
)

st.pyplot(fig1)

# ---------------- DISTRIBUTION PLOT ---------------- #

st.write("### Distribution Plot")

numeric_cols = numeric_df.columns.tolist()

selected_col = st.selectbox(
    "Select Column",
    numeric_cols
)

fig2, ax2 = plt.subplots(figsize=(8, 5))

sns.histplot(
    df[selected_col],
    kde=True,
    ax=ax2
)

ax2.set_title(f"Distribution of {selected_col}")

st.pyplot(fig2)

# ---------------- SCATTER PLOT ---------------- #

st.write("### Scatter Plot")

x_axis = st.selectbox(
    "Select X-axis",
    numeric_cols,
    index=0
)

y_axis = st.selectbox(
    "Select Y-axis",
    numeric_cols,
    index=1
)

fig3, ax3 = plt.subplots(figsize=(8, 5))

sns.scatterplot(
    x=df[x_axis],
    y=df[y_axis],
    ax=ax3
)

ax3.set_title(f"{x_axis} vs {y_axis}")

st.pyplot(fig3)

# ---------------- MODEL TRAINING ---------------- #

st.subheader("KNN Regressor Model")

# Features and target

X = df.drop('total_bill', axis=1)
y = df['total_bill']

# Keep only numeric columns in features

X = X.select_dtypes(include=np.number)

# ---------------- TRAIN TEST SPLIT ---------------- #

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ---------------- FEATURE SCALING ---------------- #

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ---------------- HYPERPARAMETER TUNING ---------------- #

st.write("### Hyperparameter Tuning")

param_grid = {
    'n_neighbors': [3, 5, 7, 9, 11],
    'weights': ['uniform', 'distance'],
    'metric': ['euclidean', 'manhattan']
}

grid_search = GridSearchCV(
    estimator=KNeighborsRegressor(),
    param_grid=param_grid,
    cv=5,
    scoring='r2',
    n_jobs=-1
)

with st.spinner("Training KNN Regressor Model..."):
    grid_search.fit(X_train_scaled, y_train)

best_model = grid_search.best_estimator_

# ---------------- PREDICTIONS ---------------- #

y_pred = best_model.predict(X_test_scaled)

# ---------------- EVALUATION METRICS ---------------- #

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_test, y_pred)

# ---------------- RESULTS ---------------- #

st.subheader("Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("MSE", round(mse, 2))

with col2:
    st.metric("RMSE", round(rmse, 2))

with col3:
    st.metric("R² Score", round(r2, 2))

# ---------------- BEST PARAMETERS ---------------- #

st.subheader("Best Hyperparameters")

st.json(grid_search.best_params_)

# ---------------- ACTUAL VS PREDICTED ---------------- #

st.subheader("Actual vs Predicted Values")

fig4, ax4 = plt.subplots(figsize=(8, 6))

ax4.scatter(y_test, y_pred, color='blue')

ax4.set_xlabel("Actual Values")
ax4.set_ylabel("Predicted Values")

ax4.set_title("Actual vs Predicted")

st.pyplot(fig4)

# ---------------- SAMPLE PREDICTION ---------------- #

st.subheader("Sample Prediction")

sample_index = st.slider(
    "Select Test Data Row",
    0,
    len(X_test) - 1,
    0
)

sample_data = X_test_scaled[sample_index].reshape(1, -1)

prediction = best_model.predict(sample_data)

st.success(f"Predicted Total Bill: ${prediction[0]:.2f}")

# ---------------- SAMPLE FEATURES ---------------- #

st.write("### Selected Sample Features")

sample_features = pd.DataFrame(
    X_test.iloc[sample_index]
).T

st.dataframe(sample_features)