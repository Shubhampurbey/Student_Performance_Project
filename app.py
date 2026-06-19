import streamlit as st

st.set_page_config(page_title='Student Performance Prediction', page_icon='🎓', layout='wide')

st.title('Student Performance Prediction System')

st.markdown('''
This app is a multi-page Streamlit project. Use the left sidebar to navigate to:
- Home
- Analytics
- Prediction
- Feature Importance

Run the individual pages from the Streamlit menu or via the sidebar pages list.
''')

st.write('Open the sidebar pages to use the dashboard.')
import streamlit as st

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

st.switch_page("pages/1_Home.py")