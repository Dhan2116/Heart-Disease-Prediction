import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("../data/heart.csv")

X = df.drop("target", axis=1)
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

from preprocessing import scale_features
X_train_sc, X_test_sc, sc = scale_features(X_train, X_test)

model = RandomForestClassifier(n_estimators=200)
model.fit(X_train_sc, y_train)

preds = model.predict(X_test_sc)
print("Accuracy:", accuracy_score(y_test, preds))

joblib.dump(model, r"C:\Users\dhany\CODING ( END OF ME! )\Heart Disease Prediction\models\models.pkl")
joblib.dump(sc, r"C:\Users\dhany\CODING ( END OF ME! )\Heart Disease Prediction\models\scaler.pkl"))
