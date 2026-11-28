import streamlit as st
import pandas as pd
import seaborn as sns 
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#loading data safely(catched so it doesn't re-read the file on)
def load_data(uploaded_file):
    if uploaded_file is not None:
        return pd.read_csv(uploaded_file)
    return pd.read_csv("StudentsPerformance.csv")
#preparing features and train the logistic regression model
@st.cache_resource
def train_model(df):
    df = df.copy()
    df["avg"] = df[["math score", "reading score", "writing score"]].mean(axis=1)
    y = (df["avg"] > 70).astype(int)

    #encoding the three categorical features
    x = pd.get_dummies(df[["gender", "lunch", "test preparation course"]], drop_first=True)

    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25, random_state=42)

    model = LogisticRegression()
    model.fit(x_train, y_train)
    acc = accuracy_score(y_test, model.predict(x_test))

    return model, acc, df, x.columns

#side bar uploader
st.title("🎓 Student Exam Performance Predictor")

uploaded_file = st.sidebar.file_uploader("upload student csv (optional)", type=["csv"])
df_raw = load_data(uploaded_file)
model, accuracy, df_clean, feature_cols = train_model(df_raw)

st.write("Model Accuracy:", round(accuracy * 100, 2), "%")

#sidebar inpur
st.sidebar.header("Student Profile")
gender = st.sidebar.selectbox("gender", df_clean["gender"].unique())
lunch = st.sidebar.selectbox("Lunch Type", df_clean["lunch"].unique())
prep = st.sidebar.selectbox("Test Preparation Course", df_clean["test preparation course"].unique())

#snippet turning three line choice into 1(gender, lunch, prep) without crashing model .predict()

input_df = pd.DataFrame({
    "gender_male": [1 if gender == "male" else 0],
    "lunch_standard": [1 if lunch == "standard" else 0],
    "test preparation course_none": 1 if prep == None else 0
})

prediction = model.predict(input_df)[0]
probability = model.predict_proba(input_df) [0][1]# probability of class 1 excelling 

#displaying metrics
col1, col2, col3 = st.columns(3)
col1.metric("prediction", "excelling (>70)" if prediction == 1 else "Needs support(<= 70)")
col2.metric("pass probability", f"{probability * 100:.1f}%")
col3.metric("Model Accuracy", f"{accuracy * 100:.1f}%")

st.subheader("Correlation Heatmap: Relation Between Subjects")

correlation = df_clean[["math score", "reading score", "writing score"]].corr()

fig, ax = plt.subplots()
sns.heatmap(correlation, annot= True, cmap= "coolwarm", ax=ax)
st.pyplot(fig)