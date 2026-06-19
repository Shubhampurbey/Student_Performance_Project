import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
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

    # Behaviour features only (exclude Final Score and administrative targets)
    exclude = ['Student_ID', 'Final Score', 'Final Result', 'Risk Level']
    X = df[[c for c in df.columns if c not in exclude + ['Grade']]]
    y = df['Grade']

    # Encode target
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    joblib.dump(le, 'models/grade_encoder.pkl')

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
        ('rf', RandomForestClassifier(class_weight='balanced', random_state=42))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42, stratify=y_enc)

    param_dist = {
        'rf__n_estimators': [100, 200, 300],
        'rf__max_depth': [None, 10, 20],
        'rf__min_samples_split': [2, 5, 10]
    }

    search = RandomizedSearchCV(pipeline, param_dist, n_iter=6, cv=3, n_jobs=-1, random_state=42)
    search.fit(X_train, y_train)

    best = search.best_estimator_
    y_pred = best.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)

    print(f"Grade Model - Accuracy: {acc:.4f}, Precision: {prec:.4f}, Recall: {rec:.4f}, F1: {f1:.4f}")

    joblib.dump(best, 'models/grade_model.pkl')
    print('Saved models/grade_model.pkl and models/grade_encoder.pkl')

    # Confusion matrix
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8,6))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix - Grade')
    plt.colorbar()
    tick_marks = np.arange(len(le.classes_))
    plt.xticks(tick_marks, le.classes_, rotation=45)
    plt.yticks(tick_marks, le.classes_)
    plt.ylabel('True label')
    plt.xlabel('Predicted label')
    plt.tight_layout()
    plt.savefig('outputs/grade_confusion_matrix.png')
    print('Saved outputs/grade_confusion_matrix.png')


if __name__ == '__main__':
    main()
