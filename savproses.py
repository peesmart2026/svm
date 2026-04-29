import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC

# 1. Load data
df = pd.read_csv('urine_labeled.csv')

# 2. Preprocessing
le = LabelEncoder()
df['Status_Encoded'] = le.fit_transform(df['Status'])

X = df[['pH', 'R', 'G', 'B']]
y = df['Status_Encoded']

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Train Model
svm_model = SVC(kernel='linear', random_state=42)
svm_model.fit(X_scaled, y)

# 4. Satukan semua objek ke dalam satu Dictionary
model_data = {
    'model': svm_model,
    'scaler': scaler,
    'label_encoder': le
}

# 5. Simpan menjadi satu file .sav
joblib.dump(model_data, 'model_urine_lengkap.sav')

print("Berhasil! Model, Scaler, dan Label Encoder disimpan dalam 'model_urine_lengkap.sav'")