import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib

# Load dataset
df = pd.read_csv('traffic_data_1100_records.csv')  # Make sure this CSV exists

# Step 1: Categorize traffic levels
def categorize_traffic(volume):
    if volume < 1100:
        return 'No Traffic'
    elif volume < 1150:
        return 'Light Traffic'
    elif volume < 1200:
        return 'Medium Traffic'
    else:
        return 'Heavy Traffic'

df['TrafficLevel'] = df['Volume'].apply(categorize_traffic)
df.drop('Volume', axis=1, inplace=True)

# Step 2: Convert Time to minutes since midnight
df["Time"] = pd.to_datetime(df["Time"], format="%H:%M").dt.hour * 60 + pd.to_datetime(df["Time"], format="%H:%M").dt.minute

# Step 3: Drop Date (not needed)
df.drop("Date", axis=1, inplace=True)

# Step 4: Encode categorical columns
categorical_cols = ["Location", "Conditions", "DayOfWeek", "Month", "Events", "DayNight", "PublicHoliday", "TrafficLevel"]
label_encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Step 5: Split dataset
X = df.drop("TrafficLevel", axis=1)
y = df["TrafficLevel"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 6: Train model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Step 7: Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Step 8: Save model and encoders
joblib.dump(model, 'traffic_model.joblib')
joblib.dump(label_encoders, 'label_encoders.joblib')
joblib.dump(X.columns.tolist(), 'feature_cols.joblib')  # Save feature order
