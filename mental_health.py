import kagglehub
import os
import pandas as pd

# Download dataset
path = kagglehub.dataset_download("bhavikjikadara/mental-health-dataset")

# Confirm files
print("Files in dataset folder:", os.listdir(path))

# Correct file name
csv_file = os.path.join(path, "Mental Health Dataset.csv")

# Load the dataset
df = pd.read_csv(csv_file)

df_cleaned = df[~df.isin(['Maybe', 'Not sure']).any(axis=1)]
df = df_cleaned.dropna()

print(df.head())
print(df.describe())     # Summary statistics for numerical columns
print(df.isnull().sum()) # Count of missing values per column

df = df.drop('Timestamp', axis=1)
print(df.columns.tolist())

df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1})
df = df.replace({'Yes': 1, 'No': 0})
df = pd.get_dummies(df, columns=['Country', 'Occupation', 'Days_Indoors', 'Mood_Swings'], drop_first=True)

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

X = df.drop('treatment', axis=1)
y = df['treatment']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))

import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, auc

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
