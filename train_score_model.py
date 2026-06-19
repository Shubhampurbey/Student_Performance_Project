import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import joblib


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def load_cleaned():
    cleaned_path = 'data/cleaned_student_performance.csv'
    raw_path = 'data/student_performance.csv'
    if os.path.exists(cleaned_path):
        return pd.read_csv(cleaned_path)
    if os.path.exists(raw_path):
        df = pd.read_csv(raw_path)
        df.to_csv(cleaned_path, index=False)
        return df
    raise FileNotFoundError('Neither cleaned_student_performance.csv nor student_performance.csv was found.')


def main():
    ensure_dir('models')
    ensure_dir('outputs')

    df = load_cleaned()

    # Avoid leakage: remove target-like columns from features
    drop_cols = ['Student_ID', 'Grade', 'Final Result', 'Risk Level']
    features = [c for c in df.columns if c not in drop_cols + ['Final Score']]

    X = df[features]
    y = df['Final Score']

    # Identify columns
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()

    numeric_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('ohe', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', numeric_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols)
    ])

    pipeline = Pipeline([
        ('pre', preprocessor),
        ('rf', RandomForestRegressor(random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Hyperparameter tuning (small search)
    param_dist = {
        'rf__n_estimators': [100, 200, 300],
        'rf__max_depth': [None, 10, 20, 30],
        'rf__min_samples_split': [2, 5, 10]
    }

    search = RandomizedSearchCV(pipeline, param_dist, n_iter=6, cv=3, n_jobs=-1, random_state=42)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print(f"Score Model - R2: {r2:.4f}, MAE: {mae:.4f}, RMSE: {rmse:.4f}")

    # Save model
    joblib.dump(best, 'models/score_model.pkl')
    print('Saved models/score_model.pkl')

    # Save scatter plot of predictions
    import matplotlib.pyplot as plt
    plt.figure(figsize=(6,6))
    plt.scatter(y_test, y_pred, alpha=0.4)
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.xlabel('Actual Final Score')
    plt.ylabel('Predicted Final Score')
    plt.title('Actual vs Predicted - Final Score')
    plt.tight_layout()
    plt.savefig('outputs/score_actual_vs_pred.png')
    print('Saved outputs/score_actual_vs_pred.png')


if __name__ == '__main__':
    main()
