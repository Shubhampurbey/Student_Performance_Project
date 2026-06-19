import os
import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title='Home — Student Performance', page_icon='🎓', layout='wide')

st.markdown(
    """
    <style>
    .dashboard-hero {
        background: linear-gradient(135deg, #111827 0%, #1e293b 100%);
        border-radius: 24px;
        padding: 40px;
        margin-bottom: 32px;
        color: #f8fafc;
        box-shadow: 0 24px 60px rgba(15, 23, 42, 0.35);
    }
    .hero-title {
        font-size: clamp(42px, 4vw, 64px);
        font-weight: 800;
        letter-spacing: -0.03em;
        margin-bottom: 0;
        white-space: nowrap;
        overflow: visible;
        word-break: normal;
    }
   .hero-subtitle {
    color: #cbd5e1;
    font-size: 30px;
    margin-top: 15px;
    margin-bottom: 0;
    opacity: 0.9;
    text-align: center;
    width: 100%;
    }
    .hero-content {
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        gap: 12px;
    }
    .hero-copy {
        color: #e2e8f0;
        font-size: 1rem;
        line-height: 1.8;
        margin-bottom: 18px;
    }
    .hero-buttons {
        display: flex;
        flex-wrap: wrap;
        gap: 14px;
        margin-bottom: 0.5rem;
    }
    .hero-buttons a,
    .hero-buttons button {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        padding: 0.95rem 1.4rem;
        border-radius: 999px;
        font-weight: 600;
        text-decoration: none;
        margin-right: 12px;
        transition: transform 0.2s ease, box-shadow 0.2s ease;
        border: none;
        cursor: pointer;
    }
    .hero-buttons a:hover,
    .hero-buttons button:hover {
        transform: translateY(-2px);
        box-shadow: 0 16px 32px rgba(15, 23, 42, 0.35);
    }
    .hero-button-primary {
        background: #3b82f6;
        color: #ffffff;
    }
    .hero-button-secondary {
        background: rgba(148, 163, 184, 0.18);
        color: #e2e8f0;
        border: 1px solid rgba(148, 163, 184, 0.28);
    }
    .dashboard-card {
        background: #111827;
        border-radius: 18px;
        padding: 20px;
        /* default card size for KPIs */
        height: 220px;
        box-sizing: border-box;
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.22);
        transition: transform 0.3s ease, box-shadow 0.3s ease;
        border: 1px solid rgba(148, 163, 184, 0.12);
        overflow: hidden;
        display: flex;
        flex-direction: column;
        justify-content: center;
        gap: 12px;
        align-items: center;
    }
    .dashboard-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 22px 42px rgba(15, 23, 42, 0.28);
    }
    .metric-icon {
        font-size: 1.65rem;
        margin-bottom: 0.8rem;
        display: block;
    }
    .metric-title {
        color: #b8c4d9;
        font-size: 0.95rem;
        margin-bottom: 0.35rem;
    }
    .metric-value {
        color: #ffffff;
        font-size: 1.75rem;
        font-weight: 800;
    }
    .insight-item {
        color: #cbd5e1;
        margin-bottom: 0.5rem;
        font-size: 0.98rem;
    }
    .feature-card .card-icon {
        font-size: 1.8rem;
        margin-bottom: 14px;
    }
    .feature-card .card-title {
        font-size: 1.05rem;
        font-weight: 700;
        margin-bottom: 0.6rem;
    }
    .feature-card .card-copy {
        color: #cbd5e1;
        line-height: 1.7;
    }
    /* feature card size override */
    .feature-card {
        height: 260px;
        padding: 25px;
        border-radius: 20px;
        display: flex;
        flex-direction: column;
        justify-content: center;
        gap: 12px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

hero_html = f"""
<div class="dashboard-hero" style="border-radius:25px;height:auto;display:flex;flex-direction:column;justify-content:center;">
    <div class="hero-content">
        <div class="hero-title">🎓 Student Performance Prediction System</div>
        <div class="hero-subtitle">AI Powered Academic Analytics Dashboard</div>
    </div>
</div>
"""
st.markdown(hero_html, unsafe_allow_html=True)

# Description outside the hero card
desc_html = """
<div class="hero-copy">Predict student performance, analyze academic trends, identify risk levels and generate actionable insights using Machine Learning.</div>
"""
st.markdown(desc_html, unsafe_allow_html=True)

# Navigation buttons below description
nav_col1, nav_col2, nav_col3 = st.columns([1,1,1], gap='large')
with nav_col1:
        if st.button('🚀 Start Prediction'):
                st.switch_page('pages/3_Prediction.py')
with nav_col2:
        if st.button('📊 View Analytics'):
                st.switch_page('pages/2_Analytics.py')
with nav_col3:
        if st.button('📈 Feature Importance'):
                st.switch_page('pages/4_Feature_Importance.py')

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
    total_students = len(df)
    avg_score = df['Final Score'].mean() if 'Final Score' in df.columns else 0
    most_common_grade = df['Grade'].mode().iat[0] if 'Grade' in df.columns and not df['Grade'].mode().empty else 'N/A'
    high_risk_students = len(df[df['Risk Level'] == 'High']) if 'Risk Level' in df.columns else 0
    pass_count = len(df[df['Final Result'].str.lower() == 'pass']) if 'Final Result' in df.columns else 0
    pass_percentage = pass_count / total_students * 100 if total_students else 0
    risk_counts = df['Risk Level'].value_counts().reindex(['Low', 'Medium', 'High']).fillna(0).astype(int) if 'Risk Level' in df.columns else pd.Series([0, 0, 0], index=['Low', 'Medium', 'High'])

    st.markdown('### Quick Overview')
    col1, col2, col3, col4 = st.columns(4, gap='large')
    cards = [
        ('👨‍🎓', 'Total Students', f'{total_students:,}'),
        ('📈', 'Average Final Score', f'{avg_score:.2f}'),
        ('🏆', 'Most Common Grade', most_common_grade),
        ('⚠️', 'High Risk Students', f'{high_risk_students:,}'),
    ]
    cols = [col1, col2, col3, col4]
    for (icon, title, value), col in zip(cards, cols):
        card_html = f'''<div class="dashboard-card" style="height:220px;padding:20px;width:100%;">
            <div class="metric-icon">{icon}</div>
            <div class="metric-title">{title}</div>
            <div class="metric-value">{value}</div>
        </div>'''
        with col:
            st.markdown(card_html, unsafe_allow_html=True)

    st.markdown('### Quick Insights')
    insight_col1, insight_col2, insight_col3 = st.columns(3, gap='large')

    with insight_col1:
        insight_html = f'''<div class="dashboard-card" style="height:260px;padding:20px;width:100%;">
            <div class="metric-icon">📚</div>
            <div class="metric-title">Academic Performance</div>
            <div class="insight-item">Average Score: <strong>{avg_score:.2f}</strong></div>
            <div class="insight-item">Pass Percentage: <strong>{pass_percentage:.1f}%</strong></div>
        </div>'''
        st.markdown(insight_html, unsafe_allow_html=True)

    with insight_col2:
        insight_html = f'''<div class="dashboard-card" style="height:260px;padding:20px;width:100%;">
            <div class="metric-icon">⚠️</div>
            <div class="metric-title">Risk Analysis</div>
            <div class="insight-item">Low Risk: <strong>{risk_counts.get("Low", 0):,}</strong></div>
            <div class="insight-item">Medium Risk: <strong>{risk_counts.get("Medium", 0):,}</strong></div>
            <div class="insight-item">High Risk: <strong>{risk_counts.get("High", 0):,}</strong></div>
        </div>'''
        st.markdown(insight_html, unsafe_allow_html=True)

    with insight_col3:
        insight_html = '''<div class="dashboard-card" style="height:260px;padding:20px;width:100%;">
            <div class="metric-icon">🎯</div>
            <div class="metric-title">Prediction Capability</div>
            <div class="insight-item">Final Score Prediction</div>
            <div class="insight-item">Grade Prediction</div>
            <div class="insight-item">Risk Prediction</div>
        </div>'''
        st.markdown(insight_html, unsafe_allow_html=True)

    st.markdown('### Visual Analytics')

    # Full-width Grade Distribution
    if 'Grade' in df.columns:
        grade_counts = df['Grade'].value_counts().sort_index()
        grade_fig = px.bar(
            x=grade_counts.index,
            y=grade_counts.values,
            labels={'x': 'Grade', 'y': 'Students'},
            title='Grade Distribution',
            text=grade_counts.values,
        )
        grade_fig.update_traces(
            marker=dict(
                color=grade_counts.values,
                colorscale='Blues',
                line=dict(width=0),
            ),
            texttemplate='%{text:.0f}',
            textposition='outside',
            hovertemplate='<b>Grade</b>: %{x}<br><b>Students</b>: %{y}<extra></extra>',
        )
        grade_fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#111827',
            plot_bgcolor='#111827',
            font_color='#f8fafc',
            margin=dict(l=20, r=20, t=50, b=20),
            xaxis=dict(showgrid=False, tickfont=dict(size=12)),
            yaxis=dict(showgrid=False, zeroline=False),
        )
        st.plotly_chart(grade_fig, use_container_width=True)
    else:
        st.warning('Grade distribution chart requires Grade column.')

    # Full-width Risk Distribution
    if 'Risk Level' in df.columns:
        risk_counts = df['Risk Level'].value_counts().reindex(['Low', 'Medium', 'High']).fillna(0)
        risk_fig = px.pie(
            values=risk_counts.values,
            names=risk_counts.index,
            title='Risk Level Distribution',
            hole=0.55,
            color_discrete_sequence=['#10b981', '#f59e0b', '#ef4444'],
        )
        risk_fig.update_traces(
            textinfo='percent+label',
            textposition='inside',
            insidetextorientation='radial',
            hovertemplate='<b>%{label}</b><br>%{percent}<extra></extra>',
        )
        risk_fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#111827',
            plot_bgcolor='#111827',
            font_color='#f8fafc',
            margin=dict(l=20, r=20, t=50, b=20),
            annotations=[
                dict(
                    text='Risk Levels',
                    x=0.5,
                    y=0.5,
                    font_size=18,
                    showarrow=False,
                    font_color='#f8fafc',
                )
            ],
        )
        st.plotly_chart(risk_fig, use_container_width=True)
    else:
        st.warning('Risk level chart requires Risk Level column.')

    st.markdown('### Academic Relationships')

    # Attendance vs Final Score (full-width)
    if {'Attendance (%)', 'Final Score'}.issubset(df.columns):
        attend_fig = px.scatter(
            df,
            x='Attendance (%)',
            y='Final Score',
            title='Attendance vs Final Score',
            hover_data=['Student_ID', 'Grade', 'Risk Level'],
            color='Final Score',
            color_continuous_scale='emrld',
        )
        attend_fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#111827',
            plot_bgcolor='#111827',
            font_color='#f8fafc',
            margin=dict(l=20, r=20, t=45, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False),
        )
        attend_fig.update_traces(marker=dict(size=10, line=dict(width=1, color='rgba(255,255,255,0.15)')))
        st.plotly_chart(attend_fig, use_container_width=True)
    else:
        st.warning('Attendance vs Final Score requires Attendance (%) and Final Score columns.')

    # Study Hours vs Final Score (full-width)
    if {'Study Hours per Day', 'Final Score'}.issubset(df.columns):
        try:
            study_fig = px.scatter(
                df.sort_values(by='Study Hours per Day'),
                x='Study Hours per Day',
                y='Final Score',
                title='Study Hours vs Final Score',
                trendline='ols',
                trendline_color_override='#60a5fa',
                hover_data=['Student_ID', 'Grade', 'Risk Level'],
            )
            study_fig.update_traces(marker=dict(size=7, color='#93c5fd'))
        except Exception:
            df_sorted = df.dropna(subset=['Study Hours per Day', 'Final Score']).sort_values(by='Study Hours per Day')
            study_fig = px.scatter(
                df_sorted,
                x='Study Hours per Day',
                y='Final Score',
                title='Study Hours vs Final Score',
                hover_data=['Student_ID', 'Grade', 'Risk Level'],
            )
            try:
                x = df_sorted['Study Hours per Day'].to_numpy()
                y = df_sorted['Final Score'].to_numpy()
                if len(x) > 1:
                    coef = np.polyfit(x, y, 1)
                    poly = np.poly1d(coef)
                    x_line = np.linspace(x.min(), x.max(), 100)
                    y_line = poly(x_line)
                    study_fig.add_trace(go.Scatter(x=x_line, y=y_line, mode='lines', name='Trendline', line=dict(color='#60a5fa', width=2)))
            except Exception:
                pass

        study_fig.update_layout(
            template='plotly_dark',
            paper_bgcolor='#111827',
            plot_bgcolor='#111827',
            font_color='#f8fafc',
            margin=dict(l=20, r=20, t=45, b=20),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=False),
        )
        st.plotly_chart(study_fig, use_container_width=True)
    else:
        st.warning('Study Hours vs Final Score requires Study Hours per Day and Final Score columns.')
    st.markdown('### Top Performers')
    top_columns = ['Student_ID', 'Final Score', 'Grade', 'Risk Level']
    if set(top_columns).issubset(df.columns):
        top_students = df.sort_values(by='Final Score', ascending=False).head(10)
        st.dataframe(top_students[top_columns].reset_index(drop=True), height=320)
    else:
        st.write('Top performers table requires Student_ID, Final Score, Grade, and Risk Level columns.')
    st.markdown('### Feature Importance Preview')
    numeric_features = df.select_dtypes(include=['number']).drop(columns=['Final Score'], errors='ignore')
    if not numeric_features.empty and 'Final Score' in df.columns:
        importance = numeric_features.corrwith(df['Final Score']).abs().sort_values(ascending=False).head(5)
        importance = importance[importance > 0]
        if not importance.empty:
            imp_fig = px.bar(
                x=importance.values[::-1],
                y=importance.index[::-1],
                orientation='h',
                labels={'x': 'Correlation', 'y': 'Feature'},
                title='Top 5 Important Factors',
            )
            imp_fig.update_traces(
                marker=dict(
                    color=importance.values[::-1],
                    colorscale='Blues',
                    line=dict(color='rgba(255,255,255,0.12)', width=1),
                ),
                texttemplate='%{x:.2f}',
                textposition='outside',
            )
            imp_fig.update_layout(
                template='plotly_dark',
                paper_bgcolor='#111827',
                plot_bgcolor='#111827',
                font_color='#f8fafc',
                margin=dict(l=20, r=20, t=40, b=20),
                xaxis=dict(showgrid=False, zeroline=False),
                yaxis=dict(showgrid=False),
            )
            st.plotly_chart(imp_fig, use_container_width=True)
        else:
            st.info('No numeric feature correlations available for importance preview.')
    else:
        st.info('Feature importance preview requires numeric feature columns and Final Score.')

    st.markdown('### Project Features')
    feature_col1, feature_col2, feature_col3, feature_col4 = st.columns(4, gap='large')
    features = [
        ('🎯', 'Grade Prediction', 'Predict student grades accurately.'),
        ('📈', 'Performance Analytics', 'Visual insights and trends.'),
        ('⚠️', 'Risk Detection', 'Identify at-risk students.'),
        ('📄', 'PDF Reports', 'Generate downloadable reports.'),
    ]
    for col, (icon, title, text) in zip([feature_col1, feature_col2, feature_col3, feature_col4], features):
        card_html = f'''<div class="dashboard-card feature-card" style="height:260px;padding:25px;width:100%;">
            <div class="card-icon">{icon}</div>
            <div class="card-title">{title}</div>
            <div class="card-copy">{text}</div>
        </div>'''
        with col:
            st.markdown(card_html, unsafe_allow_html=True)

