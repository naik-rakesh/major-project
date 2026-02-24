import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, MinMaxScaler

# Load data
df = pd.read_csv('traffic_data_200_records.csv')

# Combine date and time
df['DateTime'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])

# Sort by time and location
df = df.sort_values(by=['Location', 'DateTime'])

# Drop columns not used
df.drop(['Date', 'Time'], axis=1, inplace=True)

# Encode categorical columns
label_encoders = {}
categorical_cols = ['Location', 'Conditions', 'DayOfWeek', 'Month', 'Events', 'DayNight', 'PublicHoliday']

for col in categorical_cols:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Categorize traffic level
def categorize_traffic(volume):
    if volume < 1100:
        return 0  # No Traffic
    elif volume < 1150:
        return 1  # Light Traffic
    elif volume < 1200:
        return 2  # Medium Traffic
    else:
        return 3  # Heavy Traffic

df['TrafficLevel'] = df['Volume'].apply(categorize_traffic)
df.drop('Volume', axis=1, inplace=True)
# Normalize features
scaler = MinMaxScaler()
feature_cols = df.columns.drop(['TrafficLevel', 'DateTime'])
df[feature_cols] = scaler.fit_transform(df[feature_cols])

# Group by location to form sequences
sequence_length = 5
sequences = []
targets = []

for location in df['Location'].unique():
    df_loc = df[df['Location'] == location]
    for i in range(len(df_loc) - sequence_length):
        seq = df_loc.iloc[i:i+sequence_length][feature_cols].values
        label = df_loc.iloc[i+sequence_length]['TrafficLevel']
        sequences.append(seq)
        targets.append(label)

X = np.array(sequences)
y = np.array(targets)
import tensorflow as tf
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense

# LSTM model
inputs = Input(shape=(sequence_length, len(feature_cols)))
x = LSTM(64, return_sequences=False)(inputs)
x = Dense(32, activation='relu')(x)
outputs = Dense(4, activation='softmax')(x)

model = Model(inputs, outputs)
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

model.summary()
model.fit(X, y, epochs=10, batch_size=16, validation_split=0.2)
pred = model.predict(X[:1])
print("Predicted class:", np.argmax(pred))
