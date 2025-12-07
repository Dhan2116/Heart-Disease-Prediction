import pandas as pd
from sklearn.preprocessing import StandardScaler as sc
import joblib 

def load_data(path) :
    return pd.read_csv(r"C:\Users\dhany\CODING ( END OF ME! )\Heart Disease Prediction\data\heart_cleveland_upload.csv")

def scale_features(X_train, X_test) : 
    X_train_sc = sc.fit_transform(X_train)
    X_test_sc = sc.transform(X_test)
    return X_train_sc, X_test_sc
