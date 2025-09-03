import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from pathlib import Path

def load_model(model_path):
    return joblib.load(model_path)

def get_weeks_and_years():
    df = pd.read_csv('data/skill_demand_dataset.csv')
    df = df[df['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
    df['job-post-day'] = pd.to_datetime(df['job-post-day'], format='%Y-%m-%d', errors='coerce')
    df = df.dropna(subset=['job-post-day'])
    df['week'] = df['job-post-day'].dt.isocalendar().week
    df['year'] = df['job-post-day'].dt.year
    skills = sorted(df['skill'].unique())
    years = sorted(df['year'].unique())
    return skills, years

def predict(model, skill, year):
    train_df = pd.read_csv('data/skill_demand_dataset.csv')
    train_df = train_df[train_df['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
    train_df['week'] = pd.to_datetime(train_df['job-post-day'], format='%Y-%m-%d', errors='coerce').dt.isocalendar().week
    train_df['year'] = pd.to_datetime(train_df['job-post-day'], format='%Y-%m-%d', errors='coerce').dt.year
    # Use most frequent week
    most_freq_week = train_df['week'].mode()[0]
    input_df = pd.DataFrame({'skill': [skill], 'week': [most_freq_week], 'year': [year]})
    train_features = pd.get_dummies(train_df[['skill', 'week', 'year']])
    input_features = pd.get_dummies(input_df)
    input_features = input_features.reindex(columns=train_features.columns, fill_value=0)
    prediction = model.predict(input_features)[0]
    return prediction

def main():
    # Custom CSS for colors and fonts
    st.markdown("""
        <style>
        .main {background-color: #f5f7fa;}
        .stApp {font-family: 'Segoe UI', Arial, sans-serif;}
        .stButton>button {background-color: #2b5876; color: white; font-weight: bold;}
        .st-bb {background: #2b5876; color: white;}
        .st-cq {color: #2b5876;}
        </style>
    """, unsafe_allow_html=True)

    # Logo and project description
    logo_path = Path('logo.png')
    if logo_path.exists():
        st.image(str(logo_path), width=120)
    st.title('Skill Demand Forecast Dashboard')
    st.markdown('''
        <div style="font-size:18px; color:#2b5876; font-weight:500;">
        Predict and visualize the demand for tech skills over time using real job market data.<br>
        <ul>
        <li><b>Forecast skill demand</b> for your chosen year</li>
        <li><b>Explore trends</b> and compare skills</li>
        <li><b>Interactive charts</b> and data tables</li>
        </ul>
        </div>
    ''', unsafe_allow_html=True)

    model = load_model('models/skill_demand_rf.pkl')
    skills, years = get_weeks_and_years()
    skill = st.selectbox('Select Skill', skills)
    year = st.selectbox('Select Year', years)
    if st.button('Predict Demand'):
        pred = predict(model, skill, year)
        st.success(f"Predicted demand for {skill} in {year}: {pred:.2f}")

    st.header('Actual Skill Demand Over Time')
    df = pd.read_csv('data/skill_demand_dataset.csv')
    df = df[df['skill'] == skill]
    # Fix regex for valid date filtering (single backslash)
    df = df[df['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
    df['job-post-day'] = pd.to_datetime(df['job-post-day'], format='%Y-%m-%d', errors='coerce')
    df = df.dropna(subset=['job-post-day'])
    df = df.sort_values('job-post-day')
    if not df.empty:
        st.line_chart(df.set_index('job-post-day')['count'])
    else:
        st.info('No data available for this skill and year.')

    # More visualizations: bar chart for top skills in selected year
    st.header(f'Top 10 Skills by Demand in {year}')
    df_all = pd.read_csv('data/skill_demand_dataset.csv')
    # Fix regex for valid date filtering (single backslash)
    df_all = df_all[df_all['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
    df_all['job-post-day'] = pd.to_datetime(df_all['job-post-day'], format='%Y-%m-%d', errors='coerce')
    df_all = df_all.dropna(subset=['job-post-day'])
    df_all['year'] = df_all['job-post-day'].dt.year
    df_year = df_all[df_all['year'] == year]
    top_skills = df_year.groupby('skill')['count'].sum().sort_values(ascending=False).head(10)
    if not top_skills.empty:
        st.bar_chart(top_skills)
    else:
        st.info('No skill data available for this year.')

    # Data table for selected year
    st.header(f'Skill Demand Data Table for {year}')
    if not df_year.empty:
        st.dataframe(df_year[['job-post-day', 'skill', 'count']].sort_values(['job-post-day', 'skill']))
    else:
        st.info('No data table available for this year.')

if __name__ == '__main__':
    main()
