import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_bbc_dataset(category="business"):

    article_path = os.path.join(
        BASE_DIR,
        "dataset",
        "BBC News Summary",
        "News Articles",
        category
    )

    summary_path = os.path.join(
        BASE_DIR,
        "dataset",
        "BBC News Summary",
        "Summaries",
        category
    )

    print("Article Path:", article_path)
    print("Exists:", os.path.exists(article_path))

    article_files = sorted(os.listdir(article_path))
    summary_files = sorted(os.listdir(summary_path))

    articles = []
    summaries = []

    for article_file, summary_file in zip(article_files, summary_files):
        with open(os.path.join(article_path, article_file), "r", encoding="latin-1") as f:
            articles.append(f.read())

        with open(os.path.join(summary_path, summary_file), "r", encoding="latin-1") as f:
            summaries.append(f.read())

    return articles, summaries