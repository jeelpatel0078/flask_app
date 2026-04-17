import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import pickle
import os
import warnings

warnings.filterwarnings('ignore')

CATEGORICAL_COLUMNS = ['sex', 'smoker', 'region']


def load_and_train(csv_path='insurance_data_linear.csv'):
    """Load the insurance dataset, train the model, and return pipeline objects."""
    df = pd.read_csv(csv_path)

    df_processed = df.copy()
    label_encoders = {}
    for col in CATEGORICAL_COLUMNS:
        le = LabelEncoder()
        df_processed[col] = le.fit_transform(df_processed[col])
        label_encoders[col] = le

    X = df_processed.drop('charges', axis=1)
    y = df_processed['charges']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    model = LinearRegression()
    model.fit(X_train_scaled, y_train)

    metrics = {
        'train_mae': float(mean_absolute_error(y_train, model.predict(X_train_scaled))),
        'train_rmse': float(np.sqrt(mean_squared_error(y_train, model.predict(X_train_scaled)))),
        'train_r2': float(r2_score(y_train, model.predict(X_train_scaled))),
        'test_mae': float(mean_absolute_error(y_test, model.predict(X_test_scaled))),
        'test_rmse': float(np.sqrt(mean_squared_error(y_test, model.predict(X_test_scaled)))),
        'test_r2': float(r2_score(y_test, model.predict(X_test_scaled)))
    }

    return {
        'model': model,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'feature_columns': X.columns.tolist(),
        'metrics': metrics,
    }


def predict_charges(input_data, model_bundle):
    """Predict insurance charges for a single input dictionary."""
    feature_columns = model_bundle['feature_columns']
    label_encoders = model_bundle['label_encoders']
    scaler = model_bundle['scaler']
    model = model_bundle['model']

    new_data = pd.DataFrame([input_data], columns=feature_columns)

    for col in CATEGORICAL_COLUMNS:
        if col in new_data.columns:
            new_data[col] = label_encoders[col].transform(new_data[col])

    new_data_scaled = scaler.transform(new_data)
    prediction = model.predict(new_data_scaled)[0]
    return float(prediction)


def save_model(model_bundle, filepath='model.pkl'):
    """Save the model bundle to a pickle file."""
    with open(filepath, 'wb') as f:
        pickle.dump(model_bundle, f)


def load_model(filepath='model.pkl'):
    """Load the model bundle from a pickle file."""
    if os.path.exists(filepath):
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    return None
