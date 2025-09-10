import streamlit as st
import pandas as pd
import joblib
from datetime import datetime
from pathlib import Path
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Page configuration
st.set_page_config(
    page_title="SkillSense AI",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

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

def create_modern_chart(df, chart_type="line", title="", x_col="", y_col="", color_scheme="viridis"):
    """Create modern-looking charts with Plotly"""
    if chart_type == "line":
        fig = px.line(df, x=x_col, y=y_col, title=title, 
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family="Inter, sans-serif", size=12),
            title_font=dict(size=18, color='#1f2937'),
            xaxis=dict(gridcolor='#e5e7eb', gridwidth=1),
            yaxis=dict(gridcolor='#e5e7eb', gridwidth=1)
        )
    elif chart_type == "bar":
        fig = px.bar(df, x=x_col, y=y_col, title=title,
                    color=y_col, color_continuous_scale=color_scheme)
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(family="Inter, sans-serif", size=12),
            title_font=dict(size=18, color='#1f2937'),
            xaxis=dict(gridcolor='#e5e7eb', gridwidth=1),
            yaxis=dict(gridcolor='#e5e7eb', gridwidth=1)
        )
    return fig

def show_demand_prediction(model, skills, years):
    """Demand Prediction Tab Content"""
    st.markdown('<div class="trend-header">Skill Demand Prediction</div>', unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### Select Parameters")
        skill = st.selectbox('🎯 Choose Skill', skills, help="Select a technology skill to predict")
        year = st.selectbox('📅 Select Year', years, help="Choose target year for prediction")
        
        predict_btn = st.button('🚀 Predict Demand', key="predict_main")
    
    with col2:
        if predict_btn:
            with st.spinner('🧠 AI is analyzing market trends...'):
                pred = predict(model, skill, year)
                st.markdown(f"""
                    <div class="prediction-result">
                        <div style="font-size: 1.2rem; margin-bottom: 0.5rem;">Predicted Demand for</div>
                        <div style="font-size: 1.8rem; font-weight: 700; margin-bottom: 0.5rem;">{skill}</div>
                        <div style="font-size: 1.2rem; margin-bottom: 1rem;">in {year}</div>
                        <div style="font-size: 3rem; font-weight: 700;">{pred:.1f}</div>
                        <div style="font-size: 1rem; opacity: 0.9;">Job Postings (Predicted)</div>
                    </div>
                """, unsafe_allow_html=True)
        
        # Show skill trend chart
        st.markdown("### Historical Trend")
        df = pd.read_csv('data/skill_demand_dataset.csv')
        df = df[df['skill'] == skill]
        df = df[df['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
        df['job-post-day'] = pd.to_datetime(df['job-post-day'], format='%Y-%m-%d', errors='coerce')
        df = df.dropna(subset=['job-post-day'])
        df = df.sort_values('job-post-day')
        
        if not df.empty:
            fig = create_modern_chart(df, "line", f"Demand Trend for {skill}", "job-post-day", "count")
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info('📊 No historical data available for visualization')

def show_trend_analysis(year):
    """Trend Analysis Tab Content"""
    st.markdown('<div class="trend-header">Advanced Trend Analysis</div>', unsafe_allow_html=True)
    
    # AI Trend Analysis Section
    st.markdown("### 🤖 AI-Powered Skill Trends")
    
    col1, col2 = st.columns(2)
    with col1:
        window = st.slider('📊 Trend Analysis Window (weeks)', min_value=2, max_value=12, value=4)
    with col2:
        top_n = st.slider('🏆 Number of Skills to Analyze', min_value=3, max_value=10, value=5)
    
    analyze_btn = st.button('🔍 Analyze Market Trends', key="analyze_trends")
    
    if analyze_btn:
        try:
            from modeling import analyze_skill_trends
            with st.spinner('🧠 Analyzing market patterns...'):
                emerging, declining = analyze_skill_trends(window=window, top_n=top_n)
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 🚀 Emerging Skills")
                if not emerging.empty:
                    fig = px.bar(x=emerging.values, y=emerging.index, 
                               orientation='h', color=emerging.values,
                               color_continuous_scale='Viridis')
                    fig.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                
            with col2:
                st.markdown("#### 📉 Declining Skills")
                if not declining.empty:
                    fig = px.bar(x=declining.values, y=declining.index, 
                               orientation='h', color=declining.values,
                               color_continuous_scale='Reds')
                    fig.update_layout(height=400, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                    
        except ImportError:
            st.warning("⚠️ Advanced trend analysis module not found. Basic analysis available in other tabs.")
    
    # Top Skills Chart
    st.markdown(f"### 🏆 Top 10 Skills by Demand in {year}")
    
    df_all = pd.read_csv('data/skill_demand_dataset.csv')
    df_all = df_all[df_all['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
    df_all['job-post-day'] = pd.to_datetime(df_all['job-post-day'], format='%Y-%m-%d', errors='coerce')
    df_all = df_all.dropna(subset=['job-post-day'])
    df_all['year'] = df_all['job-post-day'].dt.year
    df_year = df_all[df_all['year'] == year]
    top_skills = df_year.groupby('skill')['count'].sum().sort_values(ascending=False).head(10)
    
    if not top_skills.empty:
        fig = px.bar(x=top_skills.index, y=top_skills.values, 
                   color=top_skills.values, color_continuous_scale='Plasma',
                   title=f"Most In-Demand Skills - {year}")
        fig.update_layout(height=500, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info('📊 No skill data available for analysis')

def show_career_recommendations(skills):
    """Career Recommendations Tab Content"""
    st.markdown('<div class="trend-header">Personalized Career Recommendations</div>', unsafe_allow_html=True)
    
    st.markdown("### 🎯 Skill Gap Analysis & Recommendations")
    
    user_skills = st.multiselect('💼 Select Your Current Skills', skills, 
                               help="Choose all the skills you currently possess")
    
    if user_skills:
        st.markdown("#### Your Current Skill Portfolio:")
        skill_tags = "".join([f'<span class="skill-tag">{skill}</span>' for skill in user_skills])
        st.markdown(skill_tags, unsafe_allow_html=True)
    
    recommend_btn = st.button('🎯 Get AI Recommendations', key="get_recommendations")
    
    if recommend_btn and user_skills:
        try:
            from modeling import recommend_skills, recommend_resources
            with st.spinner('🤖 Analyzing market gaps and generating recommendations...'):
                recommended = recommend_skills(user_skills)
                resources = recommend_resources(recommended)
            
            if recommended:
                st.markdown("#### 🚀 Recommended Skills to Learn:")
                st.markdown("Based on market analysis, these skills complement your portfolio:")
                
                for i, skill in enumerate(recommended, 1):
                    link = resources.get(skill, None)
                    if link:
                        st.markdown(f'**{i}.** [{skill}]({link}) - High market demand')
                    else:
                        st.markdown(f'**{i}.** {skill} - High market demand')
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.info("🎉 Great! You already have a well-rounded skill set for the current market.")
                
        except ImportError:
            st.warning("⚠️ Recommendation engine not available. Please ensure modeling module is properly configured.")
    
    elif recommend_btn:
        st.warning("⚠️ Please select your current skills first to get personalized recommendations.")

def show_data_explorer(year):
    """Data Explorer Tab Content"""
    st.markdown('<div class="trend-header">Data Explorer & Insights</div>', unsafe_allow_html=True)
    
    # Data Overview
    st.markdown("### 📊 Dataset Overview")
    
    df_overview = pd.read_csv('data/skill_demand_dataset.csv')
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("📋 Total Records", f"{len(df_overview):,}")
    with col2:
        st.metric("🔧 Unique Skills", f"{df_overview['skill'].nunique():,}")
    with col3:
        st.metric("📅 Date Range", f"{df_overview['job-post-day'].nunique():,} days")
    with col4:
        total_demand = df_overview['count'].sum()
        st.metric("💼 Total Job Posts", f"{total_demand:,}")
    
    # Interactive Data Table
    st.markdown(f"### 📋 Detailed Data Table - {year}")
    
    df_all = pd.read_csv('data/skill_demand_dataset.csv')
    df_all = df_all[df_all['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
    df_all['job-post-day'] = pd.to_datetime(df_all['job-post-day'], format='%Y-%m-%d', errors='coerce')
    df_all = df_all.dropna(subset=['job-post-day'])
    df_all['year'] = df_all['job-post-day'].dt.year
    df_year = df_all[df_all['year'] == year]
    
    if not df_year.empty:
        # Add filters
        col1, col2 = st.columns(2)
        with col1:
            skill_filter = st.multiselect("Filter by Skills", df_year['skill'].unique(), key="data_skill_filter")
        with col2:
            min_count = st.slider("Minimum Job Count", 0, int(df_year['count'].max()), 0, key="min_count_filter")
        
        # Apply filters
        filtered_df = df_year.copy()
        if skill_filter:
            filtered_df = filtered_df[filtered_df['skill'].isin(skill_filter)]
        filtered_df = filtered_df[filtered_df['count'] >= min_count]
        
        st.dataframe(
            filtered_df[['job-post-day', 'skill', 'count']].sort_values(['count'], ascending=False),
            use_container_width=True,
            height=400
        )
        
        # Download button
        csv = filtered_df.to_csv(index=False)
        st.download_button(
            label="📥 Download Filtered Data",
            data=csv,
            file_name=f'skill_demand_data_{year}.csv',
            mime='text/csv'
        )
    else:
        st.info('📊 No data available for the selected year')

def main():
    # Initialize session state for navigation
    if 'nav_option' not in st.session_state:
        st.session_state.nav_option = "Demand Prediction"

    # Custom CSS for modern design
    st.markdown("""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
        
        .main {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            min-height: 100vh;
        }
        
        .stApp {
            font-family: 'Inter', sans-serif;
        }
        
        .main-header {
            background: linear-gradient(135deg, #667eea, #764ba2);
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 10px 30px rgba(0,0,0,0.1);
            margin-bottom: 2rem;
            border: 1px solid rgba(255,255,255,0.2);
            backdrop-filter: blur(20px);
        }
        
        .metric-card {
            background: white;
            padding: 1.5rem;
            border-radius: 15px;
            box-shadow: 0 5px 20px rgba(0,0,0,0.1);
            border-left: 4px solid #667eea;
            margin: 1rem 0;
        }
        
        .feature-card {
            background: #e6ccff;
            padding: 2rem;
            border-radius: 20px;
            box-shadow: 0 8px 25px rgba(0,0,0,0.1);
            margin: 1rem 0;
            backdrop-filter: blur(10px);
            border: 1px solid rgba(255,255,255,0.2);
            transition: transform 0.3s ease;
        }
        
        .feature-card:hover {
            transform: translateY(-5px);
        }
        
        .nav-button {
            display: block;
            width: 100%;
            padding: 0.75rem 1rem;
            margin: 0.25rem 0;
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            border: none;
            border-radius: 15px;
            font-weight: 600;
            font-size: 16px;
            text-align: left;
            text-decoration: none;
            transition: all 0.3s ease;
            box-shadow: 0 2px 10px rgba(102,126,234,0.2);
            cursor: pointer;
        }
        
        .nav-button:hover {
            transform: translateX(5px);
            box-shadow: 0 4px 15px rgba(102,126,234,0.4);
            text-decoration: none;
            color: white;
        }
        
        .nav-button.active {
            background: linear-gradient(45deg, #764ba2, #667eea);
            transform: translateX(5px);
            box-shadow: 0 4px 15px rgba(102,126,234,0.4);
        }
        
        .prediction-result {
            background: linear-gradient(135deg, #667eea, #764ba2);
            color: white;
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            font-size: 18px;
            font-weight: 600;
            margin: 1rem 0;
            box-shadow: 0 8px 25px rgba(102,126,234,0.3);
        }
        
        .trend-header {
            background: linear-gradient(135deg, #667eea, #764ba2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-size: 2.5rem;
            font-weight: 700;
            text-align: center;
            margin: 2rem 0;
        }
        
        .section-divider {
            height: 2px;
            background: linear-gradient(90deg, transparent, #667eea, transparent);
            margin: 3rem 0;
            border-radius: 2px;
        }
        
        .skill-tag {
            display: inline-block;
            background: linear-gradient(45deg, #667eea, #764ba2);
            color: white;
            padding: 0.5rem 1rem;
            border-radius: 20px;
            margin: 0.25rem;
            font-size: 14px;
            font-weight: 500;
        }
        
        .info-box {
            background: rgba(102,126,234,0.1);
            border: 1px solid rgba(102,126,234,0.2);
            border-radius: 15px;
            padding: 1.5rem;
            margin: 1rem 0;
        }
        
        .sidebar .stSelectbox > div > div {
            background: rgba(255,255,255,0.9);
            border-radius: 10px;
        }
        
        .sidebar .stSlider > div > div > div {
            background: linear-gradient(45deg, #667eea, #764ba2);
        }
        </style>
    """, unsafe_allow_html=True)

    # Header Section
    st.markdown("""
        <div class="main-header">
            <div style="text-align: center;">
                <h1 style="font-size: 3rem; font-weight: 700; margin-bottom: 0.5rem; color:white; -webkit-background-clip: text;">
                    🚀 AI-Powered Skill Demand Forecaster
                </h1>
                <p style="font-size: 1.2rem; color: white; margin-bottom: 2rem;">
                    Predict, Analyze, and Stay Ahead of Tech Trends
                </p>
                <div style="display: flex; justify-content: center; gap: 2rem; flex-wrap: wrap;">
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; font-weight: 700; color: #667eea;">🎯</div>
                        <div style="font-weight: 600; color:#fff;">Smart Predictions</div>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; font-weight: 700; color: #667eea;">📈</div>
                        <div style="font-weight: 600; color:#fff;">Trend Analysis</div>
                    </div>
                    <div style="text-align: center;">
                        <div style="font-size: 2rem; font-weight: 700; color: #667eea;">💡</div>
                        <div style="font-weight: 600; color:#fff;">Career Insights</div>
                    </div>
                </div>
            </div>
        </div>
    """, unsafe_allow_html=True)

    # Sidebar Navigation
    with st.sidebar:
        # App Logo and Name
        st.markdown("""
            <div style="text-align: center;">
                <div style="font-size: 3rem;">🧠</div>
                <h1 style="color: #667eea; font-weight: 700; font-size: 2rem; margin: 0; line-height: 0;">SkillSense AI</h1>
                <p style="color: #764ba2; font-size: 0.9rem; font-style: italic;">sensing the future of skills</p>
            </div>
        """, unsafe_allow_html=True)
        
        st.markdown("---")
        
        # Navigation menu items
        menu_items = [
            ("🔮", "Demand Prediction"),
            ("📊", "Trend Analysis"), 
            ("💼", "Career Recommendations"),
            ("📋", "Data Explorer")
        ]
        
        # Create clickable menu items using HTML and JavaScript
        for icon, name in menu_items:
            is_active = st.session_state.nav_option == name
            active_class = "active" if is_active else ""
            
            if st.button(f"{icon} {name}", key=f"nav_{name}", use_container_width=True):
                st.session_state.nav_option = name
                st.rerun()
        
        st.markdown("---")
        
        # Quick Tips section
        st.markdown("""
            <div style="text-align: center; padding: 1rem;">
                <h3 style="color: #667eea; font-weight: 600;">💡 Quick Tips</h3>
                <div style="background: rgba(102,126,234,0.1); padding: 1rem; border-radius: 10px; margin-top: 1rem;">
                    <p style="font-size: 0.9rem; margin: 0;">Click on any menu item above to explore different aspects of AI-powered skill demand forecasting.</p>
                </div>
            </div>
        """, unsafe_allow_html=True)

    # Main Content Area
    try:
        model = load_model('models/skill_demand_rf.pkl')
        skills, years = get_weeks_and_years()
        
        # Display content based on navigation selection
        if st.session_state.nav_option == "Demand Prediction":
            show_demand_prediction(model, skills, years)
            
        elif st.session_state.nav_option == "Trend Analysis":
            # Get year from sidebar for trend analysis
            with st.sidebar:
                year = st.selectbox('📅 Select Year for Analysis', years, key="trend_year")
            show_trend_analysis(year)
            
        elif st.session_state.nav_option == "Career Recommendations":
            show_career_recommendations(skills)
            
        elif st.session_state.nav_option == "Data Explorer":
            # Get year from sidebar for data explorer
            with st.sidebar:
                year = st.selectbox('📅 Select Year for Data Explorer', years, key="explorer_year")
            show_data_explorer(year)

    except FileNotFoundError as e:
        st.error(f"📁 File not found: {e}")
        st.info("💡 Please ensure all required files are in the correct directories:")
        st.code("""
        📂 Project Structure:
        ├── models/skill_demand_rf.pkl
        ├── data/skill_demand_dataset.csv
        └── modeling.py (optional for advanced features)
        """)
    
    except Exception as e:
        st.error(f"⚠️ An error occurred: {e}")
        st.info("💡 Please check your data files and model configuration")

    # Footer
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown("""
        <div style="text-align: center; padding: 2rem; background: #e6ccff; border-radius: 20px; margin-top: 2rem;">
            <h4 style="color: #667eea; margin-bottom: 1rem;">🎓 SkillSense AI</h4>
            <p style="color: #764ba2;">Built with ❤️ using Streamlit, Machine Learning & Modern Design Principles</p>
            <div style="margin-top: 1rem;">
                <span style="background: linear-gradient(45deg, #667eea, #764ba2); color: white; padding: 0.5rem 1rem; border-radius: 20px; margin: 0 0.5rem;">🤖 AI-Powered</span>
                <span style="background: linear-gradient(45deg, #667eea, #764ba2); color: white; padding: 0.5rem 1rem; border-radius: 20px; margin: 0 0.5rem;">📊 Data-Driven</span>
                <span style="background: linear-gradient(45deg, #667eea, #764ba2); color: white; padding: 0.5rem 1rem; border-radius: 20px; margin: 0 0.5rem;">🚀 Future-Ready</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

if __name__ == '__main__':
    main()