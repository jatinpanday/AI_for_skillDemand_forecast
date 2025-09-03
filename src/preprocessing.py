import nltk
nltk.download("stopwords")

import pandas as pd
import re
from nltk.corpus import stopwords

stop_words = set(stopwords.words("english"))

def clean_text(text: str) -> str:
    """Basic text cleaning: lowercase, remove symbols & stopwords."""
    if not isinstance(text, str):  # skip NaN or non-string
        return ""
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)  # keep only letters & spaces
    text = " ".join([word for word in text.split() if word not in stop_words])
    return text.strip()

def extract_skills(df: pd.DataFrame, skill_list: list, col: str = "job-desc") -> pd.DataFrame:
    """Extract mentioned skills from job description column."""
    def find_skills(text):
        if not isinstance(text, str):  # skip NaN
            return []
        text_lower = text.lower()
        return [skill for skill in skill_list if skill.lower() in text_lower]
    
    df["skills_extracted"] = df[col].apply(find_skills)
    return df
