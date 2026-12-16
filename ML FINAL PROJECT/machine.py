import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler


# 1. Load Dataset

df = pd.read_csv('C:/Users/Ahtsham-Riaz/Downloads/ML FINAL PROJECT/WA_Fn-UseC_-HR-Employee-Attrition.csv')

print(df.info())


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

print("Model Training Completed!")


# 8. Model Evaluation

y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("Classification Report:")
print(classification_report(y_test, y_pred))


# 9. Attrition Graph

df['Attrition'].value_counts().plot(kind='bar')

plt.title('Employee Attrition Count')
plt.xlabel('Attrition (1=>chor gai, 0>=nahi chora bahi na company)')
plt.ylabel('Employees')
plt.show()


# 10. Confusion Matrix Graph
cm = confusion_matrix(y_test, y_pred)

labels = [
    [f'TN = {cm[0][0]}', f'FP = {cm[0][1]}'],
    [f'FN = {cm[1][0]}', f'TP = {cm[1][1]}']
]

sns.heatmap(cm, annot=labels, fmt='', cmap='Blues')

plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# 11. K-Means Clustering

scaler = StandardScaler()

scaled_data = scaler.fit_transform(X)

kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

df['Cluster'] = kmeans.fit_predict(scaled_data)

print(df[['Age', 'MonthlyIncome', 'Cluster']].head())


# 12. Clustering Graph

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

plt.show()




sns.barplot(data=df, x='Cluster', y='Attrition')

plt.title('Attrition Rate in Each Employee Group')
plt.xlabel('Employee Groups')
plt.ylabel('Attrition Rate')
plt.show()

# 13. Save Model

joblib.dump(model, 'employee_attrition_model.pkl')

print("Model Saved Successfully")