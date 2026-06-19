import os
import streamlit as st
import pandas as pd
import joblib
import numpy as np
import plotly.graph_objects as go
from io import BytesIO
from datetime import datetime

st.set_page_config(page_title='Prediction — Student Performance', page_icon='🎓', layout='wide')

DARK_STYLE = """
<style>
body {
    background-color: #090b10;
    color: #e6eef8;
}
section.main {
    background-color: #0f131c;
}
.stApp {
    background: #090b10;
}
h1, h2, h3, h4, h5, h6 {
    color: #f8fafc;
}
.stButton>button {
    background-color: #2563eb;
    color: white;
}
.stMetric {
    background: #111827 !important;
    border: 1px solid #374151 !important;
    border-radius: 15px !important;
    padding: 15px !important;
}
.stMetric span {
    color: #e6eef8 !important;
}
.card {
    background: #111827;
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 18px;
    padding: 24px;
    box-shadow: 0 20px 45px rgba(0,0,0,0.25);
}
.kpi-card {
    background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(30,41,59,0.95));
    border-radius: 18px;
    padding: 20px;
    color: #f8fafc;
}
.small-label {
    color: #94a3b8;
}
.badge {
    border-radius: 12px;
    padding: 8px 14px;
    font-weight: 700;
    letter-spacing: 0.02em;
}
.green { background: #16a34a; }
.yellow { background: #f59e0b; }
.red { background: #dc2626; }
.gray { background: #475569; }
</style>
"""

st.markdown(DARK_STYLE, unsafe_allow_html=True)

@st.cache_data(show_spinner=False)
def load_dataset():
    cleaned_path = 'data/cleaned_student_performance.csv'
    raw_path = 'data/student_performance.csv'
    if os.path.exists(cleaned_path):
        return pd.read_csv(cleaned_path, dtype={'Student_ID': str})
    if os.path.exists(raw_path):
        return pd.read_csv(raw_path, dtype={'Student_ID': str})
    return pd.DataFrame()

@st.cache_data(show_spinner=False)
def format_student_id(student_id):
    sid = str(student_id).strip().upper()
    if sid.endswith('.0'):
        sid = sid[:-2]
    sid = ''.join(ch for ch in sid if ch.isalnum())
    if sid.startswith('S'):
        sid = sid[1:]
    sid = sid.zfill(4)
    return 'S' + sid

@st.cache_resource(show_spinner=False)
def load_models():
    models = {}
    for name in ['score', 'grade', 'result', 'risk']:
        path = f'models/{name}_model.pkl'
        try:
            models[name] = joblib.load(path)
        except Exception:
            models[name] = None
    encoders = {}
    for name in ['grade', 'result', 'risk']:
        path = f'models/{name}_encoder.pkl'
        try:
            encoders[name] = joblib.load(path)
        except Exception:
            encoders[name] = None
    try:
        mappings = joblib.load('models/mappings.pkl')
    except Exception:
        mappings = {}
    return models, encoders, mappings

models, encoders, mappings = load_models()
dataset = load_dataset()

if 'pred_history' not in st.session_state:
    st.session_state.pred_history = []
if 'search_profile' not in st.session_state:
    st.session_state.search_profile = None
if 'search_query' not in st.session_state:
    st.session_state.search_query = ''

FEATURE_COLUMNS = [
    'Age', 'Gender', 'Attendance (%)', 'Study Hours per Day',
    'Homework Completion (%)', 'Previous Exam Score', 'Class Participation (%)',
    'Sleep Hours', 'Assignment Score', 'Internet Quality', 'Stress Level',
    'Extra Coaching', 'Study_Intensity', 'Assignment_to_Homework',
    'AgeGroup_<=17', 'AgeGroup_18-20', 'AgeGroup_21-23', 'AgeGroup_24+'
]

FIELD_MAP = {
    'Student_ID': 'Student ID',
    'Age': 'Age',
    'Gender': 'Gender',
    'Attendance (%)': 'Attendance',
    'Study Hours per Day': 'Study Hours',
    'Homework Completion (%)': 'Homework',
    'Previous Exam Score': 'Previous Score',
    'Class Participation (%)': 'Participation',
    'Sleep Hours': 'Sleep Hours',
    'Internet Quality': 'Internet Quality',
    'Stress Level': 'Stress Level',
    'Assignment Score': 'Assignment Score',
    'Extra Coaching': 'Extra Coaching'
}

GENDER_MAP = {
    0: 'Female',
    1: 'Male',
    2: 'Other',
    '0': 'Female',
    '1': 'Male',
    '2': 'Other',
    'FEMALE': 'Female',
    'MALE': 'Male',
    'OTHER': 'Other'
}
STRESS_MAP = {
    0: 'Low',
    1: 'Medium',
    2: 'High',
    '0': 'Low',
    '1': 'Medium',
    '2': 'High',
    'LOW': 'Low',
    'MEDIUM': 'Medium',
    'HIGH': 'High'
}
INTERNET_MAP = {
    0: 'Poor',
    1: 'Average',
    2: 'Good',
    '0': 'Poor',
    '1': 'Average',
    '2': 'Good',
    'POOR': 'Poor',
    'AVERAGE': 'Average',
    'GOOD': 'Good'
}
COACHING_MAP = {
    0: 'No',
    1: 'Yes',
    '0': 'No',
    '1': 'Yes',
    'NO': 'No',
    'YES': 'Yes'
}
RISK_MAP = {
    'LOW': 'Low',
    'MEDIUM': 'Medium',
    'HIGH': 'High',
    'LOWER': 'Low',
    'HIGHER': 'High'
}


def normalize_student_id(student_id):
    if student_id is None:
        return ''
    sid = str(student_id).strip().upper()
    if sid.endswith('.0'):
        sid = sid[:-2]
    if sid.startswith('S'):
        sid = sid[1:]
    sid = ''.join(ch for ch in sid if ch.isalnum())
    return sid.zfill(4)


def find_student(student_id, df):
    sid = normalize_student_id(student_id)
    if sid == '' or df.empty:
        return None
    df_search = df.copy()
    df_search['sid_norm'] = (
        df_search['Student_ID'].astype(str)
            .str.upper()
            .str.replace(r'[^0-9A-Z]', '', regex=True)
            .str.lstrip('S')
            .str.zfill(4)
    )
    match = df_search[df_search['sid_norm'] == sid]
    if match.empty:
        return None
    row = match.iloc[0].to_dict()
    row['Student_ID'] = format_student_id(row.get('Student_ID', ''))
    return row


def build_feature_vector(profile):
    row = {
        'Age': profile.get('Age', 18),
        'Gender': profile.get('Gender', 'Male'),
        'Attendance (%)': profile.get('Attendance (%)', 0.0),
        'Study Hours per Day': profile.get('Study Hours per Day', 0.0),
        'Homework Completion (%)': profile.get('Homework Completion (%)', 0.0),
        'Previous Exam Score': profile.get('Previous Exam Score', 0.0),
        'Class Participation (%)': profile.get('Class Participation (%)', 0.0),
        'Sleep Hours': profile.get('Sleep Hours', 0.0),
        'Assignment Score': profile.get('Assignment Score', 0.0),
        'Internet Quality': profile.get('Internet Quality', 'Average'),
        'Stress Level': profile.get('Stress Level', 'Medium'),
        'Extra Coaching': profile.get('Extra Coaching', 'No')
    }
    row['Study_Intensity'] = row['Study Hours per Day'] * (row['Attendance (%)'] / 100.0)
    row['Assignment_to_Homework'] = row['Assignment Score'] / (row['Homework Completion (%)'] + 1e-6)

    age_val = row['Age']
    row['AgeGroup_<=17'] = 1 if age_val <= 17 else 0
    row['AgeGroup_18-20'] = 1 if 18 <= age_val <= 20 else 0
    row['AgeGroup_21-23'] = 1 if 21 <= age_val <= 23 else 0
    row['AgeGroup_24+'] = 1 if age_val >= 24 else 0

    if mappings:
        row['Gender'] = mappings.get('Gender', {}).get(row['Gender'], {'Male': 0, 'Female': 1}.get(row['Gender'], 2))
        row['Extra Coaching'] = mappings.get('Extra Coaching', {}).get(row['Extra Coaching'], {'Yes': 1, 'No': 0}.get(row['Extra Coaching'], 0))
        row['Internet Quality'] = mappings.get('Internet Quality', {}).get(row['Internet Quality'], {'Poor': 0, 'Average': 1, 'Good': 2}.get(row['Internet Quality'], 1))
        row['Stress Level'] = mappings.get('Stress Level', {}).get(row['Stress Level'], {'Low': 0, 'Medium': 1, 'High': 2}.get(row['Stress Level'], 1))
    else:
        row['Gender'] = {'Male': 0, 'Female': 1}.get(row['Gender'], 2)
        row['Extra Coaching'] = {'Yes': 1, 'No': 0}.get(row['Extra Coaching'], 0)
        row['Internet Quality'] = {'Poor': 0, 'Average': 1, 'Good': 2}.get(row['Internet Quality'], 1)
        row['Stress Level'] = {'Low': 0, 'Medium': 1, 'High': 2}.get(row['Stress Level'], 1)

    feature_vector = pd.DataFrame([row])
    for col in FEATURE_COLUMNS:
        if col not in feature_vector.columns:
            feature_vector[col] = 0
    return feature_vector[FEATURE_COLUMNS]


def predict_performance(feature_vector):
    results = {}
    score_value = None

    if models.get('score') is not None:
        try:
            score_value = float(np.round(models['score'].predict(feature_vector)[0], 1))
            results['Predicted Final Score'] = f'{score_value} / 100'
        except Exception:
            results['Predicted Final Score'] = 'Unavailable'
    else:
        results['Predicted Final Score'] = 'Unavailable'

    for label_name, model_name in [('Predicted Grade', 'grade'), ('Predicted Result', 'result'), ('Predicted Risk Level', 'risk')]:
        if models.get(model_name) is not None:
            try:
                code = models[model_name].predict(feature_vector)[0]
                encoder = encoders.get(model_name)
                results[label_name] = encoder.inverse_transform([code])[0] if encoder is not None else 'Unavailable'
            except Exception:
                results[label_name] = 'Unavailable'
        else:
            results[label_name] = 'Unavailable'

    return results, score_value


def student_profile_card(profile):
    student_id = profile.get('Student_ID', 'Manual')
    risk_level = profile.get('Risk Level', profile.get('Predicted Risk Level', '—'))
    attendance = profile.get('Attendance (%)', '—')
    study_hours = profile.get('Study Hours per Day', '—')
    sleep_hours = profile.get('Sleep Hours', '—')
    stress_level = profile.get('Stress Level', '—')
    homework = profile.get('Homework Completion (%)', '—')
    previous_score = profile.get('Previous Exam Score', '—')
    participation = profile.get('Class Participation (%)', '—')
    internet_quality = profile.get('Internet Quality', '—')
    extra_coaching = profile.get('Extra Coaching', '—')
    gender_value = profile.get('Gender', '—')

    # Convert encoded values into readable text for dashboard display
    gender_value = GENDER_MAP.get(gender_value, gender_value)
    stress_level = STRESS_MAP.get(stress_level, stress_level)
    internet_quality = INTERNET_MAP.get(internet_quality, internet_quality)
    extra_coaching = COACHING_MAP.get(extra_coaching, extra_coaching)
    risk_level = RISK_MAP.get(str(risk_level).upper(), risk_level)

    if attendance != '—':
        attendance = f'{attendance} %'
    if homework != '—':
        homework = f'{homework} %'
    if participation != '—':
        participation = f'{participation} %'

    row1_col1, row1_col2, row1_col3, row1_col4 = st.columns(4)
    row1_col1.metric('Student ID', student_id)
    row1_col2.metric('Age', profile.get('Age', '—'))
    row1_col3.metric('Gender', gender_value)
    row1_col4.metric('Risk Level', risk_level)

    st.markdown('<br>', unsafe_allow_html=True)

    row2_col1, row2_col2, row2_col3, row2_col4 = st.columns(4)
    row2_col1.metric('Attendance', attendance)
    row2_col2.metric('Study Hours', study_hours)
    row2_col3.metric('Sleep Hours', sleep_hours)
    row2_col4.metric('Stress', stress_level)

    st.markdown('<br>', unsafe_allow_html=True)

    row3_col1, row3_col2, row3_col3, row3_col4 = st.columns(4)
    row3_col1.metric('Homework', homework)
    row3_col2.metric('Previous Score', previous_score)
    row3_col3.metric('Participation', participation)
    row3_col4.metric('Internet', internet_quality)


def render_kpi_cards(results):
    col1, col2, col3, col4 = st.columns(4)
    col1.metric('Predicted Final Score', results.get('Predicted Final Score', 'Unavailable'))
    col2.metric('Predicted Grade', results.get('Predicted Grade', 'Unavailable'))
    col3.metric('Predicted Final Result', results.get('Predicted Result', 'Unavailable'))
    col4.metric('Predicted Risk Level', results.get('Predicted Risk Level', 'Unavailable'))


def render_radar(profile):
    radar_values = [
        float(profile.get('Attendance (%)', 0)),
        min(float(profile.get('Study Hours per Day', 0)) * 10, 100),
        float(profile.get('Homework Completion (%)', 0)),
        float(profile.get('Class Participation (%)', 0)),
        float(profile.get('Assignment Score', 0))
    ]
    categories = ['Attendance', 'Study Hours', 'Homework', 'Participation', 'Assignment']
    fig = go.Figure(go.Scatterpolar(r=radar_values + [radar_values[0]], theta=categories + [categories[0]], fill='toself', line_color='#60a5fa'))
    fig.update_layout(template='plotly_dark', polar=dict(radialaxis=dict(visible=True, range=[0,100])), showlegend=False, margin=dict(l=20,r=20,t=20,b=20), height=380)
    st.plotly_chart(fig, use_container_width=True)


def render_performance_meter(score):
    if score is not None:
        st.metric('Performance Meter', f'{score} / 100')
        st.progress(int(np.clip(score, 0, 100)))
    else:
        st.info('Score unavailable until prediction completes.')


def build_recommendations(score, profile):
    recs = []
    if score is not None:
        if score >= 85:
            recs.append('Maintain this high performance and keep consistent review.')
        elif score >= 70:
            recs.append('Target weak topics and preserve good habits.')
        else:
            recs.append('Create a weekly study plan and stay on track.')
    if profile.get('Attendance (%)', 100) < 85:
        recs.append('Raise attendance above 85% for better results.')
    if profile.get('Study Hours per Day', 0) < 4:
        recs.append('Study 4–6 hours daily with focused breaks.')
    if profile.get('Stress Level', 'Low') == 'High':
        recs.append('Add stress-management practices to your routine.')
    if not recs:
        recs.append('Continue current routines and review progress weekly.')
    return recs


def build_pdf_bytes(student_info, predictions, recommendations):
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.lib.units import inch
        from reportlab.pdfgen import canvas
    except Exception:
        return None
    buffer = BytesIO()
    c = canvas.Canvas(buffer, pagesize=letter)
    width, height = letter
    y = height - inch
    c.setFont('Helvetica-Bold', 16)
    c.drawString(inch, y, 'Student Performance Report')
    y -= 0.4 * inch
    c.setFont('Helvetica', 10)
    for label, value in student_info.items():
        c.drawString(inch, y, f'{label}: {value}')
        y -= 0.22 * inch
    y -= 0.18 * inch
    c.setFont('Helvetica-Bold', 12)
    c.drawString(inch, y, 'Predicted Outcome')
    y -= 0.28 * inch
    c.setFont('Helvetica', 10)
    for label, value in predictions.items():
        c.drawString(inch, y, f'{label}: {value}')
        y -= 0.22 * inch
    y -= 0.18 * inch
    c.setFont('Helvetica-Bold', 12)
    c.drawString(inch, y, 'Recommendations')
    y -= 0.28 * inch
    c.setFont('Helvetica', 10)
    for rec in recommendations:
        c.drawString(inch, y, f'- {rec}')
        y -= 0.22 * inch
        if y < inch:
            c.showPage()
            y = height - inch
    c.save()
    buffer.seek(0)
    return buffer.read()


st.markdown('# 🎓 Student Search System')
st.markdown('Select a prediction mode and generate student performance forecasts with clean visuals, history, and report export.')

if dataset.empty:
    st.error('Dataset not found. Please add data/student_performance.csv or data/cleaned_student_performance.csv.')
    st.stop()

missing_models = [name for name, model in models.items() if model is None]
if missing_models:
    st.warning(f'Models missing: {", ".join(missing_models)}. Some predictions will show Unavailable values.')

mode = st.radio('Prediction Mode', ['Search by Student ID', 'Manual Input'], horizontal=True)

prediction_profile = None
prediction_results = None
prediction_score = None
prediction_student_id = 'Manual'

if mode == 'Search by Student ID':
    with st.form('search_form'):
        st.markdown('### Search Existing Student')
        sid_col, _ = st.columns([3, 1])
        with sid_col:
            student_id = st.text_input('Student ID', value=st.session_state.search_query, placeholder='S3000')
        submit_search = st.form_submit_button('Load Student Profile')

    if submit_search:
        st.session_state.search_query = student_id
        profile = find_student(student_id, dataset)
        st.session_state.search_profile = profile
        if profile is None:
            st.error('Student Record Not Found')
        else:
            st.success('Student record loaded successfully.')

    profile = st.session_state.search_profile
    if profile:
        st.markdown('### Student Profile')
        student_profile_card(profile)
        st.markdown('<br>', unsafe_allow_html=True)
        predict_btn = st.button('Predict Performance', type='primary')
        if predict_btn:
            prediction_profile = profile
            prediction_student_id = profile.get('Student_ID', 'Unknown')
    else:
        st.info('Enter a Student ID and click Load Student Profile to begin.')

else:
    with st.form('manual_form'):
        st.markdown('### Manual Prediction')
        left, right = st.columns(2)
        with left:
            age = st.number_input('Age', min_value=10, max_value=100, value=18)
            gender = st.selectbox('Gender', ['Male', 'Female', 'Other'])
            attendance = st.slider('Attendance (%)', 0.0, 100.0, 90.0)
            study_hours = st.slider('Study Hours per Day', 0.0, 24.0, 3.0)
            homework_completion = st.slider('Homework Completion (%)', 0.0, 100.0, 80.0)
        with right:
            previous_score = st.slider('Previous Exam Score', 0.0, 100.0, 70.0)
            participation = st.slider('Class Participation (%)', 0.0, 100.0, 75.0)
            sleep_hours = st.slider('Sleep Hours', 0.0, 12.0, 7.5)
            internet_quality = st.selectbox('Internet Quality', ['Poor', 'Average', 'Good'])
            stress_level = st.selectbox('Stress Level', ['Low', 'Medium', 'High'])
            assignment_score = st.slider('Assignment Score', 0.0, 100.0, 78.0)
            extra_coaching = st.selectbox('Extra Coaching', ['No', 'Yes'])
        submit_manual = st.form_submit_button('Predict Performance')

    if submit_manual:
        prediction_profile = {
            'Age': age,
            'Gender': gender,
            'Attendance (%)': attendance,
            'Study Hours per Day': study_hours,
            'Homework Completion (%)': homework_completion,
            'Previous Exam Score': previous_score,
            'Class Participation (%)': participation,
            'Sleep Hours': sleep_hours,
            'Assignment Score': assignment_score,
            'Internet Quality': internet_quality,
            'Stress Level': stress_level,
            'Extra Coaching': extra_coaching
        }
        prediction_student_id = 'Manual'
        st.markdown('### Input Summary')
        student_profile_card(prediction_profile)

if prediction_profile is not None:
    prediction_results, prediction_score = predict_performance(build_feature_vector(prediction_profile))
    history_entry = {
        'timestamp': datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC'),
        'Student ID': prediction_student_id,
        'Final Score': prediction_results.get('Predicted Final Score', 'Unavailable'),
        'Grade': prediction_results.get('Predicted Grade', 'Unavailable'),
        'Result': prediction_results.get('Predicted Result', 'Unavailable'),
        'Risk': prediction_results.get('Predicted Risk Level', 'Unavailable')
    }
    st.session_state.pred_history.insert(0, history_entry)

    st.markdown('---')
    st.markdown('### Prediction Output')
    render_kpi_cards(prediction_results)

    col1, col2 = st.columns([3, 1])
    with col1:
        st.markdown('#### Student Strength Radar')
        render_radar(prediction_profile)
    with col2:
        st.markdown('#### Performance Meter')
        render_performance_meter(prediction_score)

    recommendations = build_recommendations(prediction_score, prediction_profile)
    st.markdown('### Recommendations')
    for item in recommendations:
        st.markdown(f'- {item}')

    pdf_bytes = build_pdf_bytes({**{'Student ID': prediction_student_id}, **prediction_profile}, prediction_results, recommendations)
    if pdf_bytes is not None:
        st.download_button('Download Student Report (PDF)', data=pdf_bytes, file_name='student_report.pdf', mime='application/pdf')
    else:
        text_report = '\n'.join([f'{k}: {v}' for k, v in {**{'Student ID': prediction_student_id}, **prediction_profile, **prediction_results}.items()] + [''] + recommendations)
        st.download_button('Download Student Report (TXT)', data=text_report, file_name='student_report.txt', mime='text/plain')

st.markdown('---')
st.markdown('### Prediction History')
if st.session_state.pred_history:
    history_df = pd.DataFrame(st.session_state.pred_history)
    st.dataframe(history_df)
    csv_data = history_df.to_csv(index=False).encode('utf-8')
    st.download_button('Export History as CSV', data=csv_data, file_name='prediction_history.csv', mime='text/csv')
else:
    st.info('Prediction history will appear once predictions are made.')
