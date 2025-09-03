import pandas as pd
from src.data_collection import load_local_data
from src.preprocessing import clean_text, extract_skills
from src.feature_engineering import generate_skill_trends, add_rolling_average
from src.modeling import forecast_skill
from src.visualization import plot_heatmap, plot_interactive

# Example skill dictionary (can be expanded)
SKILL_LIST = [
    "python", "java", "c++", "c#", "javascript", "typescript", "php", "ruby on rails",
    "go", "swift", "kotlin", "scala", "r", "matlab", "perl",

    "html", "css", "bootstrap", "tailwind", "sass", "jquery",
    "react", "angular", "vue", "nextjs", "nodejs", "express", "django", "flask",
    "spring", "dotnet", "asp.net", "asp.net core", "laravel",

    "sql", "mysql", "postgresql", "oracle", "mongodb", "cassandra", "redis",
    "elasticsearch", "neo4j", "firebase",

    "aws", "azure", "gcp", "docker", "kubernetes", "cicd", "jenkins", "git",
    "github", "gitlab", "bitbucket", "terraform", "ansible", "puppet",

    "hadoop", "spark", "hive", "kafka", "airflow",

    "machine learning", "deep learning", "artificial intelligence",
    "natural language processing", "computer vision",
    "tensorflow", "pytorch", "scikit-learn", "xgboost", "transformers",

    "pandas", "numpy", "matplotlib", "seaborn", "plotly", "tableau", "power bi",
    "excel", "statistics", "data visualization",

    "api", "rest api", "graphql", "microservices", "system design",
    "distributed systems", "cloud computing", "devops",

    "cybersecurity", "penetration testing", "blockchain", "cryptography",
    "linux", "unix", "shell scripting", "bash", "powershell",

    "agile", "scrum", "jira", "project management", "communication skills"
]

def run_pipeline():
    # Step 1: Load dataset
    df = load_local_data("data/jobs_scrapedData.csv")
    
    # Step 2: Collect skills from dot-gt columns
    dot_gt_cols = [col for col in df.columns if col.startswith("dot-gt")]
    df["skills_extracted"] = df[dot_gt_cols].apply(
        lambda row: [str(skill).strip().lower() for skill in row if pd.notna(skill)],
        axis=1
    )

    # Step 3: Feature Engineering (normalize job-post-day)
    trends = generate_skill_trends(df, date_col="job-post-day")
    trends = add_rolling_average(trends)
    
    # Step 3.5: Find forecastable skills (with >1 datapoint)
    skill_counts = trends.groupby("skills_extracted")["count"].count().reset_index()
    valid_skills = skill_counts[skill_counts["count"] > 1]["skills_extracted"]

    print("Skills available for forecasting:", valid_skills.tolist())

    # Step 4: Forecast multiple valid skills
    for skill in valid_skills:
        try:
            forecast = forecast_skill(trends, skill=skill)
            print(f"\nForecast for {skill}:")
            print(forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail())
        except Exception as e:
            print(f"Skipping {skill}: {e}")
    
    # Step 5: Visualization
    plot_heatmap(trends)
    plot_interactive(trends)

if __name__ == "__main__":
    run_pipeline()
