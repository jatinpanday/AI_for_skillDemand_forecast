def predict_skill_demand(model_path, skill, week, year):
    """Predict demand for a given skill, week, and year."""
    import joblib
    import pandas as pd
    # Load model
    model = joblib.load(model_path)
    # Prepare input features
    input_df = pd.DataFrame({
        'skill': [skill],
        'week': [week],
        'year': [year]
    })
    input_features = pd.get_dummies(input_df)
    # Align columns with model training
    # Load training columns from last training set
    train_df = pd.read_csv('data/skill_demand_dataset.csv')
    train_df = train_df[train_df['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
    train_df['week'] = pd.to_datetime(train_df['job-post-day'], format='%Y-%m-%d', errors='coerce').dt.isocalendar().week
    train_df['year'] = pd.to_datetime(train_df['job-post-day'], format='%Y-%m-%d', errors='coerce').dt.year
    train_features = pd.get_dummies(train_df[['skill', 'week', 'year']])
    # Reindex input to match training columns
    input_features = input_features.reindex(columns=train_features.columns, fill_value=0)
    # Predict
    prediction = model.predict(input_features)[0]
    print(f"Predicted demand for skill '{skill}' in week {week}, {year}: {prediction:.2f}")
    return prediction
def plot_actual_vs_predicted(model_path):
    """Plot actual vs predicted skill demand for test set."""
    import joblib
    import pandas as pd
    import matplotlib.pyplot as plt
    # Load data
    df = pd.read_csv('data/skill_demand_dataset.csv')
    df = df[df['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
    df['job-post-day'] = pd.to_datetime(df['job-post-day'], format='%Y-%m-%d', errors='coerce')
    df = df.dropna(subset=['job-post-day'])
    df['week'] = df['job-post-day'].dt.isocalendar().week
    df['year'] = df['job-post-day'].dt.year
    X = pd.get_dummies(df[['skill', 'week', 'year']])
    y = df['count']
    # Split data
    from sklearn.model_selection import train_test_split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    # Load model
    model = joblib.load(model_path)
    y_pred = model.predict(X_test)
    # Plot
    plt.figure(figsize=(8,4))
    plt.scatter(y_test, y_pred, alpha=0.5)
    plt.xlabel('Actual Demand')
    plt.ylabel('Predicted Demand')
    plt.title('Actual vs Predicted Skill Demand')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--')
    plt.show()
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import joblib
import os

def train_model(input_path, model_path):
    # Load processed skill demand dataset
    df = pd.read_csv(input_path)
    # Only keep rows where job-post-day looks like a date (YYYY-MM-DD)
    df = df[df['job-post-day'].astype(str).str.match(r'\d{4}-\d{2}-\d{2}')]
    df['job-post-day'] = pd.to_datetime(df['job-post-day'], format='%Y-%m-%d', errors='coerce')
    df = df.dropna(subset=['job-post-day'])
    df['week'] = df['job-post-day'].dt.isocalendar().week
    df['year'] = df['job-post-day'].dt.year

    # Encode skills as categorical features
    X = pd.get_dummies(df[['skill', 'week', 'year']])
    y = df['count']

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Train model
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Evaluate
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    print(f"Model trained. MSE: {mse:.2f}")

    # Save model
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_model(
        "data/skill_demand_dataset.csv",
        "models/skill_demand_rf.pkl"
    )
import pandas as pd
from prophet import Prophet

def forecast_skill(trends: pd.DataFrame, skill: str, periods: int = 8) -> pd.DataFrame:
    """Forecast demand for a given skill using Prophet."""
    
    # Ensure 'date' column exists
    if "date" not in trends.columns:
        if "job-post-day" in trends.columns:
            trends = trends.rename(columns={"job-post-day": "date"})
        else:
            raise KeyError("No suitable date column found in trends DataFrame")
    
    # Normalize skills
    trends["skills_extracted"] = trends["skills_extracted"].str.lower()
    skill = skill.lower()
    
    # Filter for the given skill
    df = trends[trends["skills_extracted"] == skill][["date", "count"]]
    df = df.rename(columns={"date": "ds", "count": "y"})
    
    if len(df) < 2:
        raise ValueError(f"Not enough data points to forecast for skill: {skill} (found {len(df)})")
    
    # Fit Prophet model
    model = Prophet()
    model.fit(df)
    
    # Make forecast
    future = model.make_future_dataframe(periods=periods, freq="W")
    forecast = model.predict(future)
    
    return forecast
