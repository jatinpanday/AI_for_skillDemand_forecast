# 🧠 SkillSense AI: Job Skill Demand Forecasting System

## Overview
SkillSense AI is an AI-powered system that predicts, analyzes, and visualizes the demand for technology skills in the job market. Built with Streamlit, machine learning, and modern design principles, this application helps users stay ahead of tech trends, make informed career decisions, and explore job market insights.

## Features
- 🔮 **Demand Prediction:** Predict future demand for specific tech skills using a trained machine learning model.
- 📊 **Trend Analysis:** Visualize emerging and declining skills, and analyze market trends over time.
- 💼 **Career Recommendations:** Get personalized skill recommendations and learning resources based on your current skill set.
- 📋 **Data Explorer:** Interactively explore, filter, and download job and skill demand data.

## Project Structure
```
├── main.py
├── requirements.txt
├── README.md
├── data/
│   ├── jobs_scrapedData.csv
│   └── skill_demand_dataset.csv
├── models/
│   └── skill_demand_rf.pkl
└── src/
	├── dashboard.py
	├── data_collection.py
	├── feature_engineering.py
	├── modeling.py
	├── preprocess_skills.py
	├── preprocessing.py
	└── visualization.py
```

## Getting Started

### 🚀 1. Clone the Repository
```sh
git clone <repo-url>
cd AI_for_skillDemand_forecast
```

### 📦 2. Install Dependencies
```sh
pip install -r requirements.txt
```

### 🗂️ 3. Prepare Data and Model
- Place your skill demand dataset in `data/skill_demand_dataset.csv`.
- Place the trained model in `models/skill_demand_rf.pkl`.
- (Optional) Use `data_collection.py` to collect or update job data.

### 🏃‍♂️ 4. Run the Dashboard
```sh
streamlit run src/dashboard.py
```

## Data Sources
- 📦 **Kaggle Datasets:** Download job and skill datasets from Kaggle (see [Kaggle Job Datasets](https://www.kaggle.com/search?q=job+skills)).
- 🌐 **Other Job Boards:** You can extend data collection to other sources using `data_collection.py`.

## How to Use
1. 🔮 **Demand Prediction:** Select a skill and year to predict job demand.
2. 📊 **Trend Analysis:** Analyze skill trends and discover top skills for a selected year.
3. 💼 **Career Recommendations:** Get AI-powered suggestions for skills to learn based on your current skills.
4. 📋 **Data Explorer:** Filter, view, and download detailed job and skill data.

## Customization
- 🛠️ Update or retrain the model using your own data and the scripts in `src/`.
- 🎨 Modify the dashboard UI and features in `src/dashboard.py`.

## License
📝 This project is for educational and research purposes. Please respect data source terms and LinkedIn's policies if collecting new data.

## Acknowledgements
- [🌟 Streamlit](https://streamlit.io/)
- [🤖 scikit-learn](https://scikit-learn.org/)
- [📦 Kaggle Datasets](https://www.kaggle.com/)
- [📈 Plotly](https://plotly.com/python/)

---
Built with ❤️ by Jatin Panday