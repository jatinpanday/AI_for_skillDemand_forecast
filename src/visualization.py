import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

def plot_heatmap(trends: pd.DataFrame):
    """Generate heatmap of skill demand over time."""
    pivot = trends.pivot(index="date", columns="skills_extracted", values="count").fillna(0)
    plt.figure(figsize=(10, 6))
    sns.heatmap(pivot.T, cmap="YlGnBu", cbar=True)
    plt.title("Skill Frequency Heatmap")
    plt.xlabel("Week")
    plt.ylabel("Skill")
    plt.show()

def plot_interactive(trends: pd.DataFrame):
    """Interactive line chart using Plotly."""
    fig = px.line(trends, x="date", y="count", color="skills_extracted", title="Skill Demand Over Time")
    fig.show()
