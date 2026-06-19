import os
import streamlit as st
import pandas as pd
import plotly.express as px

st.title('Analytics')

@st.cache_data
def load_data():
    cleaned_path = 'data/cleaned_student_performance.csv'
    raw_path = 'data/student_performance.csv'
    if os.path.exists(cleaned_path):
        try:
            return pd.read_csv(cleaned_path)
        except Exception:
            pass
    if os.path.exists(raw_path):
        try:
            df = pd.read_csv(raw_path)
            df.to_csv(cleaned_path, index=False)
            return df
        except Exception:
            return None
    return None

df = load_data()
if df is None:
    st.warning('Dataset not found. Please add data/student_performance.csv.')
else:
    st.subheader('Final Score Distribution')
    if 'Final Score' in df.columns:
        fig = px.histogram(df, x='Final Score', nbins=50)
        st.plotly_chart(fig, use_container_width=True, key='final_score_hist')

    st.subheader('Grade Distribution')
    if 'Grade' in df.columns:
        fig = px.pie(df, names='Grade')
        st.plotly_chart(fig, use_container_width=True, key='grade_pie')

    st.subheader('Correlation Heatmap (numeric)')
    num = df.select_dtypes(include='number')
    if not num.empty:
        st.dataframe(num.corr())

    st.markdown('---')
    st.subheader('Dataset Preview')
    st.dataframe(df.head())

    col1, col2, col3 = st.columns(3)
    with col1:
        if 'Gender' in df.columns:
            fig = px.pie(df, names='Gender', title='Gender Distribution')
            st.plotly_chart(fig, use_container_width=True, key='gender_distribution')
    with col2:
        if 'Risk Level' in df.columns:
            fig2 = px.pie(df, names='Risk Level', title='Risk Level Distribution')
            st.plotly_chart(fig2, use_container_width=True, key='risk_level_distribution')
    with col3:
        if 'Final Score' in df.columns:
            st.metric('Average Final Score', round(df['Final Score'].mean(), 2))

    if {'Grade'}.issubset(df.columns):
        fig3 = px.histogram(df, x='Grade', title='Grade Distribution')
        st.plotly_chart(fig3, use_container_width=True, key='grade_distribution')

    if {'Attendance (%)', 'Final Score', 'Grade'}.issubset(df.columns):
        fig4 = px.scatter(df, x='Attendance (%)', y='Final Score', color='Grade', title='Attendance vs Final Score')
        st.plotly_chart(fig4, use_container_width=True, key='attendance_vs_score_1')
        fig5 = px.scatter(df, x='Study Hours per Day', y='Final Score', color='Grade', title='Study Hours vs Final Score')
        st.plotly_chart(fig5, use_container_width=True, key='study_hours_vs_score_1')

st.markdown('---')
st.subheader('Home Page')

st.markdown('Overview and KPIs')

@st.cache_data
def load_metrics():
    cleaned_path = 'data/cleaned_student_performance.csv'
    raw_path = 'data/student_performance.csv'
    if os.path.exists(cleaned_path):
        try:
            return pd.read_csv(cleaned_path)
        except Exception:
            pass
    if os.path.exists(raw_path):
        try:
            df = pd.read_csv(raw_path)
            df.to_csv(cleaned_path, index=False)
            return df
        except Exception:
            return None
    return None

df = load_metrics()
if df is None:
    st.warning('Dataset not found. Please add data/student_performance.csv.')
else:
    st.metric('👥 Total Students', len(df))
    if 'Final Score' in df.columns:
        st.metric('📈 Avg Final Score', f"{df['Final Score'].mean():.2f}")
    if 'Grade' in df.columns:
        st.metric('🏆 Most Common Grade', df['Grade'].mode().iat[0])
    if 'Risk Level' in df.columns:
        st.metric('⚠️ High Risk Students', len(df[df['Risk Level'] == 'High']))

    st.markdown('---')
    st.subheader('Top 10 Students')
    if {'Student_ID', 'Final Score', 'Grade'}.issubset(df.columns):
        top_students = df.sort_values(by='Final Score', ascending=False).head(10)
        st.dataframe(top_students[['Student_ID', 'Final Score', 'Grade']])
    else:
        st.write('Student performance preview is not available for the current dataset.')