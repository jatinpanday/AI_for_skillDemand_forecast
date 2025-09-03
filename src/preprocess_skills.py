from datetime import datetime, timedelta
import re
import pandas as pd
import os

def preprocess_skills(input_path, output_path):
    def relative_to_date(rel_str, ref_date=None):
        """Convert relative date string to absolute date."""
        if ref_date is None:
            ref_date = datetime.today()
        rel_str = str(rel_str).lower().strip()
        if rel_str == "today":
            return ref_date.date()
        if rel_str == "yesterday":
            return (ref_date - timedelta(days=1)).date()
        match = re.match(r"(\d+)\s+(day|week|month|year)s?\s+ago", rel_str)
        if match:
            num = int(match.group(1))
            unit = match.group(2)
            if unit == "day":
                return (ref_date - timedelta(days=num)).date()
            elif unit == "week":
                return (ref_date - timedelta(weeks=num)).date()
            elif unit == "month":
                # Approximate a month as 30 days
                return (ref_date - timedelta(days=30*num)).date()
            elif unit == "year":
                # Approximate a year as 365 days
                return (ref_date - timedelta(days=365*num)).date()
        # If not matched, return original string
        return rel_str
    # Load the scraped data
    df = pd.read_csv(input_path, on_bad_lines='skip')

    # Gather all skill columns (they start from 'dot-gt' onwards)
    skill_cols = [col for col in df.columns if col.startswith("dot-gt")]

    # Convert relative dates to absolute dates
    df['job-post-day'] = df['job-post-day'].apply(relative_to_date)

    # Melt the dataframe to get one skill per row
    skills_df = df.melt(
        id_vars=["job-post-day"], 
        value_vars=skill_cols, 
        var_name="skill_col", 
        value_name="skill"
    )

    # Drop rows with missing skills
    skills_df = skills_df.dropna(subset=["skill"])

    # Group by skill and job-post-day to get skill counts per day
    skill_counts = (
        skills_df.groupby(["job-post-day", "skill"])
        .size()
        .reset_index(name="count")
    )

    # Save the processed dataset
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    skill_counts.to_csv(output_path, index=False)
    print(f"Saved processed dataset to {output_path}")

if __name__ == "__main__":
    preprocess_skills(
        "data/jobs_scrapedData.csv",
        "data/skill_demand_dataset.csv"
    )
