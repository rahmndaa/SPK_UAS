import pandas as pd
import pickle
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import os

df = pd.read_csv("data/cleaned_animal_disease_prediction.csv")

# target
TARGET = "Disease_Prediction"
FEATURES = ["Age", "Weight", "Duration", "Symptom_1", "Symptom_2", "Symptom_3"]

# normalisasi Duration jika perlu (contoh simple)
df["Duration"] = df["Duration"].astype(str).str.extract(r'(\d+)').astype(float)

# --- buat encoder yang fit pada semua gejala gabungan ---
symptom_cols = ["Symptom_1","Symptom_2","Symptom_3"]
all_symptoms = pd.unique(df[symptom_cols].values.ravel())
le_symptom = LabelEncoder()
le_symptom.fit([str(s) for s in all_symptoms])

# encode symptom columns
for col in symptom_cols:
    df[col] = le_symptom.transform(df[col].astype(str))

# encode target (jika target kategorikal)
le_target = LabelEncoder()
df[TARGET] = le_target.fit_transform(df[TARGET].astype(str))

# scale numeric
scaler = StandardScaler()
df[["Age","Weight","Duration"]] = scaler.fit_transform(df[["Age","Weight","Duration"]])

X = df[FEATURES]
y = df[TARGET]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=150, random_state=42)
model.fit(X_train, y_train)

os.makedirs("model", exist_ok=True)
pickle.dump(model, open("model/model.pkl","wb"))
pickle.dump(le_symptom, open("model/encoder.pkl","wb"))
pickle.dump(scaler, open("model/scaler.pkl","wb"))
pickle.dump(le_target, open("model/label_target.pkl","wb"))  # optional
print("Retrain selesai dan artifacts disimpan di folder model/")
