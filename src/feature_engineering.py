import pandas as pd
from datetime import datetime, timedelta

def normalize_job_post_day(value: str) -> str:
    """Convert 'X days ago' / 'today' / '30+ days ago' into a real date string."""
    today = datetime.today()
    value = str(value).lower().strip()

    if "today" in value:
        return today.strftime("%Y-%m-%d")
    elif "just posted" in value:
        return today.strftime("%Y-%m-%d")
    elif "hour" in value:  # e.g., "5 hours ago"
        return today.strftime("%Y-%m-%d")
    elif "day" in value:  # e.g., "2 days ago" or "30+ days ago"
        num = "".join([c for c in value if c.isdigit()])
        num_days = int(num) if num else 30
        return (today - timedelta(days=num_days)).strftime("%Y-%m-%d")
    else:
        return None  # fallback if parsing fails

def generate_skill_trends(df: pd.DataFrame, date_col: str = "job-post-day") -> pd.DataFrame:
    """Aggregate skill counts per week."""

    # Normalize job-post-day values
    df[date_col] = df[date_col].apply(normalize_job_post_day)
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")

    # Drop rows with invalid dates
    df = df.dropna(subset=[date_col])

    trends = (
        df.explode("skills_extracted")
          .groupby([pd.Grouper(key=date_col, freq="W"), "skills_extracted"])
          .size()
          .reset_index(name="count")
          .rename(columns={date_col: "date"})   # ✅ Fix here
    )
    return trends

def add_rolling_average(trends: pd.DataFrame, window: int = 4) -> pd.DataFrame:
    """Add rolling average of skill counts (default = 4 weeks)."""
    trends["rolling_avg"] = (
        trends.groupby("skills_extracted")["count"]
              .transform(lambda x: x.rolling(window).mean())
    )
    return trends
