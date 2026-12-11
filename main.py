from utils.dataset_loader import load_bbc_dataset

articles, summaries = load_bbc_dataset("business")

print("Total Articles:", len(articles))
print("Total Summaries:", len(summaries))

print("\n========== ARTICLE ==========\n")
print(articles[0][:1000])

print("\n========== SUMMARY ==========\n")
print(summaries[0])