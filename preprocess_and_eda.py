import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import joblib


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def load_data(path="data/student_performance.csv"):
    df = pd.read_csv(path)
    return df


def basic_info(df):
    print("\nData types:\n", df.dtypes)
    print("\nMissing values:\n", df.isna().sum())
    print("\nBasic stats:\n", df.describe(include='all').T)


def fill_missing(df):
    # Numeric: median
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols:
        median = df[c].median()
        df[c] = df[c].fillna(median)

    # Categorical: mode
    cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    for c in cat_cols:
        mode = df[c].mode()
        if len(mode) > 0:
            df[c] = df[c].fillna(mode[0])
        else:
            df[c] = df[c].fillna('Unknown')

    return df


def cap_outliers_iqr(df, cols=None):
    if cols is None:
        cols = df.select_dtypes(include=[np.number]).columns.tolist()

    for c in cols:
        Q1 = df[c].quantile(0.25)
        Q3 = df[c].quantile(0.75)
        IQR = Q3 - Q1
        lower = Q1 - 1.5 * IQR
        upper = Q3 + 1.5 * IQR
        df[c] = np.where(df[c] < lower, lower, df[c])
        df[c] = np.where(df[c] > upper, upper, df[c])

    return df


def feature_engineering(df):
    # Study intensity: study hours scaled by attendance
    if 'Study Hours per Day' in df.columns and 'Attendance (%)' in df.columns:
        df['Study_Intensity'] = df['Study Hours per Day'] * (df['Attendance (%)'] / 100.0)

    # Assignment completion ratio (assignment score / homework completion)
    if 'Assignment Score' in df.columns and 'Homework Completion (%)' in df.columns:
        df['Assignment_to_Homework'] = df['Assignment Score'] / (df['Homework Completion (%)'] + 1e-6)

    # Binned age
    if 'Age' in df.columns:
        df['Age_Group'] = pd.cut(df['Age'], bins=[0, 17, 20, 23, 100], labels=['<=17','18-20','21-23','24+'])

    return df


def encode_categoricals(df):
    mappings = {}

    # Gender map
    if 'Gender' in df.columns:
        gmap = {'Male': 0, 'Female': 1}
        # keep 'Other' as 2
        df['Gender'] = df['Gender'].map(lambda x: gmap.get(x, 2))
        mappings['Gender'] = gmap

    # Extra Coaching
    if 'Extra Coaching' in df.columns:
        cmap = {'Yes': 1, 'No': 0}
        df['Extra Coaching'] = df['Extra Coaching'].map(lambda x: cmap.get(x, 0))
        mappings['Extra Coaching'] = cmap

    # Internet Quality
    if 'Internet Quality' in df.columns:
        imap = {'Poor': 0, 'Average': 1, 'Good': 2}
        df['Internet Quality'] = df['Internet Quality'].map(lambda x: imap.get(x, 1))
        mappings['Internet Quality'] = imap

    # Stress Level
    if 'Stress Level' in df.columns:
        smap = {'Low': 0, 'Medium': 1, 'High': 2}
        df['Stress Level'] = df['Stress Level'].map(lambda x: smap.get(x, 1))
        mappings['Stress Level'] = smap

    # Age_Group one-hot
    if 'Age_Group' in df.columns:
        dummies = pd.get_dummies(df['Age_Group'], prefix='AgeGroup')
        df = pd.concat([df.drop(columns=['Age_Group']), dummies], axis=1)

    return df, mappings


def save_mappings(mappings, path='models/mappings.pkl'):
    ensure_dir(os.path.dirname(path) or '.')
    joblib.dump(mappings, path)


def make_plots(df, outdir='outputs'):
    ensure_dir(outdir)

    # Final Score distribution
    if 'Final Score' in df.columns:
        fig = px.histogram(df, x='Final Score', nbins=50, title='Final Score Distribution')
        try:
            fig.write_image(os.path.join(outdir, 'final_score_hist.png'))
        except Exception:
            pass
        fig.write_html(os.path.join(outdir, 'final_score_hist.html'))

    # Grade pie
    if 'Grade' in df.columns:
        fig = px.pie(df, names='Grade', title='Grade Distribution')
        try:
            fig.write_image(os.path.join(outdir, 'grade_pie.png'))
        except Exception:
            pass
        fig.write_html(os.path.join(outdir, 'grade_pie.html'))

    # Risk Level pie
    if 'Risk Level' in df.columns:
        fig = px.pie(df, names='Risk Level', title='Risk Level Distribution')
        try:
            fig.write_image(os.path.join(outdir, 'risk_pie.png'))
        except Exception:
            pass
        fig.write_html(os.path.join(outdir, 'risk_pie.html'))

    # Attendance vs Final Score
    if 'Attendance (%)' in df.columns and 'Final Score' in df.columns:
        fig = px.scatter(df, x='Attendance (%)', y='Final Score', color='Grade', title='Attendance vs Final Score')
        try:
            fig.write_image(os.path.join(outdir, 'attendance_vs_score.png'))
        except Exception:
            pass
        fig.write_html(os.path.join(outdir, 'attendance_vs_score.html'))

    # Study Hours vs Final Score
    if 'Study Hours per Day' in df.columns and 'Final Score' in df.columns:
        fig = px.scatter(df, x='Study Hours per Day', y='Final Score', color='Grade', title='Study Hours vs Final Score')
        try:
            fig.write_image(os.path.join(outdir, 'study_vs_score.png'))
        except Exception:
            pass
        fig.write_html(os.path.join(outdir, 'study_vs_score.html'))

    # Correlation heatmap
    corr = df.select_dtypes(include=[np.number]).corr()
    plt.figure(figsize=(10, 8))
    sns.heatmap(corr, annot=False, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'correlation_heatmap.png'))
    plt.close()


def main():
    ensure_dir('outputs')
    ensure_dir('models')

    df = load_data()
    print('\nLoaded dataset rows:', len(df))

    basic_info(df)

    df = df.drop_duplicates()
    df = fill_missing(df)
    df = cap_outliers_iqr(df)
    df = feature_engineering(df)
    df, mappings = encode_categoricals(df)

    # Save cleaned dataset
    ensure_dir('data')
    cleaned_path = 'data/cleaned_student_performance.csv'
    df.to_csv(cleaned_path, index=False)
    print(f'Cleaned dataset saved to {cleaned_path}')

    # Save mappings
    save_mappings(mappings, path='models/mappings.pkl')
    print('Categorical mappings saved to models/mappings.pkl')

    # Make plots
    make_plots(df, outdir='outputs')
    print('Plots saved to outputs/')

    # Print dataset statistics
    print('\nValue counts:')
    for col in ['Grade', 'Risk Level', 'Final Result']:
        if col in df.columns:
            print(f'--- {col} ---')
            print(df[col].value_counts())


if __name__ == '__main__':
    main()
