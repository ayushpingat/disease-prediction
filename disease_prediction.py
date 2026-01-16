# Disease Prediction System - Fixed Version
# Import Libraries
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1️⃣ Load Dataset
df = pd.read_csv("Disease_symptom_dataset.csv")  # make sure CSV is in the same folder
print("First 5 rows of dataset:")
print(df.head())

# 2️⃣ Check for missing values
print("\nMissing values in each column:")
print(df.isnull().sum())

# 3️⃣ Encode Target Column (Disease)
df['Disease'] = LabelEncoder().fit_transform(df['Disease'])

# 4️⃣ Encode All Categorical Feature Columns
categorical_cols = ['Fever', 'Cough', 'Fatigue', 'Difficulty Breathing', 
                    'Gender', 'Blood Pressure', 'Cholesterol Level', 'Outcome Variable']

for col in categorical_cols:
    df[col] = LabelEncoder().fit_transform(df[col])

# Optional: check the encoding
print("\nSample after encoding:")
print(df.head())

# 5️⃣ Split into Features (X) and Target (y)
X = df.drop("Disease", axis=1)
y = df["Disease"]

# 6️⃣ Train-Test Split (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print("\nShapes of train/test sets:")
print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)

# 7️⃣ Train a Decision Tree Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 8️⃣ Make Predictions
y_pred = model.predict(X_test)

# 9️⃣ Evaluate Model
accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy of Decision Tree:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 🔹 Optional: Predict for a new patient
# Example: new_patient = [[1, 0, 1, 0, 25, 1, 0, 1, 0]]  # numeric values for features
# new_pred = model.predict(new_patient)
# print("Predicted Disease:", LabelEncoder().inverse_transform(new_pred))
