import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import pickle

# Load dataset
df = pd.read_csv('dataset.csv')

# Label Encoding
le_gender = LabelEncoder()
le_activity = LabelEncoder()
le_goal = LabelEncoder()
le_recommendation = LabelEncoder()

df['gender'] = le_gender.fit_transform(df['gender'])
df['activity'] = le_activity.fit_transform(df['activity'])
df['goal'] = le_goal.fit_transform(df['goal'])
df['recommendation'] = le_recommendation.fit_transform(df['recommendation'])

# Features
X = df[['age', 'gender', 'height', 'weight', 'activity', 'goal']]

# Target
y = df['recommendation']

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Model
model = RandomForestClassifier()

model.fit(X_train, y_train)

# Save model
pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(le_gender, open('gender.pkl', 'wb'))
pickle.dump(le_activity, open('activity.pkl', 'wb'))
pickle.dump(le_goal, open('goal.pkl', 'wb'))
pickle.dump(le_recommendation, open('recommendation.pkl', 'wb'))

print("Model Trained Successfully")