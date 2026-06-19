import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

st.title('Feature Importance')

st.write('Feature importances for each saved model (if available)')

def plot_importances(model, feature_names):
    if not hasattr(model.named_steps['rf'], 'feature_importances_'):
        st.warning('Model does not expose feature_importances_')
        return
    importances = model.named_steps['rf'].feature_importances_
    inds = np.argsort(importances)[::-1]
    names = feature_names
    plt.figure(figsize=(10,6))
    plt.title('Feature Importances')
    plt.bar(range(len(importances)), importances[inds], align='center', color='#0ea5e9')
    plt.xticks(range(len(importances)), [names[i] for i in inds], rotation=90)
    plt.tight_layout()
    st.pyplot(plt)
    plt.close()

for model_name in ['score', 'grade', 'result', 'risk']:
    try:
        model = joblib.load(f'models/{model_name}_model.pkl')
    except Exception:
        model = None

    if model is None:
        st.warning(f'{model_name.capitalize()} model not found.')
        continue

    st.subheader(f'{model_name.capitalize()} Model Feature Importances')
    try:
        pre = model.named_steps['pre']
        num_cols = pre.transformers_[0][2]
        cat_cols = pre.transformers_[1][2]
        feature_names = list(num_cols) + list(cat_cols)
    except Exception:
        feature_names = [f'f{i}' for i in range(len(model.named_steps['rf'].feature_importances_))]
    plot_importances(model, feature_names)
