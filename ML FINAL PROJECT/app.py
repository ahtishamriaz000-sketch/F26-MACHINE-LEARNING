import io
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler


# 0. Streamlit Page Design

st.set_page_config(page_title="Employee Attrition Dashboard", page_icon="📊", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@500;700&display=swap');
h1, h2, h3 {font-family: 'Sora', sans-serif !important;}
.hero {background: linear-gradient(120deg, #101A3D, #23408E); color: #fff;
       padding: 2rem 2.4rem; border-radius: 18px; margin-bottom: 1.2rem;
       border-bottom: 6px solid #FFB000;}
.hero h1 {color: #fff; margin: 0; padding: 0; font-size: 2.3rem;}
.hero p {margin: .5rem 0 0; opacity: .85;}
.stTabs [data-baseweb="tab"] {font-weight: 700; padding: .6rem 1rem;}
</style>
<div class="hero"><h1>Employee Attrition Dashboard</h1>
<p>Machine Learning Final Project: Random Forest aur K-Means</p></div>
""", unsafe_allow_html=True)

sns.set_theme(style="whitegrid", palette="deep")


def show_plot():
    plt.tight_layout()
    st.pyplot(plt.gcf())
    plt.close()


tab_data, tab_model, tab_graphs, tab_cluster, tab_predict = st.tabs(
    ["📁 Data", "🤖 Model", "📈 Graphs", "👥 Clustering", "🔮 Prediction"])


# 1. Load Dataset

df = pd.read_csv('C:/Users/Ahtsham-Riaz/Downloads/ML FINAL PROJECT/WA_Fn-UseC_-HR-Employee-Attrition.csv')

info = io.StringIO()
df.info(buf=info)

with tab_data:
    st.subheader("Dataset")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total Employees", len(df), border=True)
    c2.metric("Total Columns", df.shape[1], border=True)
    c3.metric("Attrition Rate", f"{(df['Attrition'] == 'Yes').mean():.1%}", border=True)
    st.dataframe(df.head(20))
    with st.expander("Dataset Info"):
        st.code(info.getvalue())


# 2. Missing Values

nums_cols = df.select_dtypes(include=['int64', 'float64']).columns
text_cols = df.select_dtypes(include=['object', 'str']).columns

df[nums_cols] = df[nums_cols].fillna(df[nums_cols].median())

for col in text_cols:
    df[col] = df[col].fillna(df[col].mode()[0])


# 3. Drop Unnecessary Columns

df.drop(['EmployeeCount', 'Over18', 'StandardHours', 'EmployeeNumber'], axis=1, inplace=True)


# 4. Encoding

text_cols = df.select_dtypes(include=['object', 'str']).columns

le = LabelEncoder()

for col in text_cols:
    if df[col].nunique() == 2:
        df[col] = le.fit_transform(df[col])
    else:
        df = pd.get_dummies(df, columns=[col], dtype=int)


# 5. X and y Separation

X = df.drop('Attrition', axis=1)
y = df['Attrition']


# 6. Train-Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)


# 7. Random Forest Training

model = RandomForestClassifier(random_state=42)

model.fit(X_train, y_train)


# 8. Model Evaluation

y_pred = model.predict(X_test)

with tab_model:
    st.success("Model Training Completed!")
    report = classification_report(y_test, y_pred, output_dict=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{accuracy_score(y_test, y_pred):.2%}", border=True)
    c2.metric("Precision (Attrition)", f"{report['1']['precision']:.2%}", border=True)
    c3.metric("Recall (Attrition)", f"{report['1']['recall']:.2%}", border=True)
    st.subheader("Confusion Matrix")
    st.dataframe(pd.DataFrame(confusion_matrix(y_test, y_pred),
                              index=["Actual 0", "Actual 1"],
                              columns=["Predicted 0", "Predicted 1"]))
    st.subheader("Classification Report")
    st.code(classification_report(y_test, y_pred))


# 9. Attrition Graph

with tab_graphs:
    left, right = st.columns(2)

with left:
    plt.figure(figsize=(7, 5))
    df['Attrition'].value_counts().plot(kind='bar', color=['#23408E', '#FFB000'])

    plt.title('Employee Attrition Count')
    plt.xlabel('Attrition (1=>chor gai, 0>=nahi chora bahi na company)')
    plt.ylabel('Employees')
    show_plot()


# 10. Confusion Matrix Graph
cm = confusion_matrix(y_test, y_pred)

labels = [
    [f'TN = {cm[0][0]}', f'FP = {cm[0][1]}'],
    [f'FN = {cm[1][0]}', f'TP = {cm[1][1]}']
]

with right:
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=labels, fmt='', cmap='Blues')

    plt.title('Confusion Matrix')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    show_plot()

# 11. K-Means Clustering

scaler = StandardScaler()

scaled_data = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

df['Cluster'] = kmeans.fit_predict(scaled_data)

with tab_cluster:
    st.subheader("Cluster Sample")
    st.dataframe(df[['Age', 'MonthlyIncome', 'Cluster']].head())
    left, right = st.columns(2)


# 12. Clustering Graph

with left:
    plt.figure(figsize=(8, 5))

    sns.scatterplot(
        data=df,
        x='Age',
        y='MonthlyIncome',
        hue='Cluster',
        palette='Set1'
    )

    plt.title('Employee Clustering using K-Means')
    plt.xlabel('Employee Age (Years)')
    plt.ylabel('Monthly Income')
    plt.legend(title='Employee Groups')
    plt.grid(True)

    show_plot()

with right:
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x='Cluster', y='Attrition')

    plt.title('Attrition Rate in Each Employee Group')
    plt.xlabel('Employee Groups')
    plt.ylabel('Attrition Rate')
    show_plot()

# 13. Save Model

joblib.dump(model, 'employee_attrition_model.pkl')

with tab_model:
    st.success("Model Saved Successfully")


# 14. Prediction (Naya Part)

with tab_predict:
    st.subheader("Employee company chore ga ya nahi?")
    number = st.number_input("Employee select karein (row number)", 1, len(X), 1)
    person = X.iloc[[number - 1]].copy()

    c1, c2 = st.columns(2)
    for place, col in zip([c1, c2, c1], ['Age', 'MonthlyIncome', 'YearsAtCompany']):
        person[col] = place.slider(col, int(X[col].min()), int(X[col].max()),
                                   int(person[col].iloc[0]), key=f"{col}_{number}")
    overtime = c2.radio("OverTime", ["No", "Yes"], index=int(person['OverTime'].iloc[0]),
                        horizontal=True, key=f"overtime_{number}")
    person['OverTime'] = int(overtime == "Yes")

    risk = model.predict_proba(person)[0][1]
    st.metric("Chor kar jane ka chance", f"{risk:.0%}", border=True)
    st.progress(float(risk))
    if model.predict(person)[0] == 1:
        st.error("Ye employee company chor sakta hai")
    else:
        st.success("Ye employee company mein rehne wala lagta hai")