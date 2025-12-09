import pandas as pd

df = pd.read_csv("data/cleaned_animal_disease_prediction.csv")

print("==== Nama Kolom ====")
print(df.columns)

print("\n==== 5 Baris Pertama ====")
print(df.head())
