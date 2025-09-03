import pandas as pd
import requests
from bs4 import BeautifulSoup

def load_local_data(filepath: str) -> pd.DataFrame:
    """Load local CSV/Excel job postings dataset safely."""
    try:
        # Try normal read
        return pd.read_csv(filepath)
    except pd.errors.ParserError:
        # Fallback for inconsistent rows
        return pd.read_csv(filepath, engine="python", on_bad_lines="skip")

def scrape_job_postings(url: str, limit: int = 100) -> pd.DataFrame:
    """Scrape job postings from a given URL (dummy placeholder)."""
    postings = []
    # Example scraping logic (to implement later):
    # response = requests.get(url)
    # soup = BeautifulSoup(response.text, "html.parser")
    # for job in soup.select(".job-listing")[:limit]:
    #     title = job.select_one(".job-title").get_text(strip=True)
    #     desc = job.select_one(".job-desc").get_text(strip=True)
    #     postings.append({"title": title, "job-desc": desc})
    return pd.DataFrame(postings)
