from summarizer import Summarizer
from utils.dataset_loader import load_bbc_dataset
from utils.evaluation import calculate_rouge

print("Loading BERT Extractive Summarizer...")

articles, reference_summaries = load_bbc_dataset("business")

article = articles[0]
reference = reference_summaries[0]

bert_model = Summarizer()

generated_summary = bert_model(article, num_sentences=3)

print("\n========== GENERATED SUMMARY ==========\n")
print(generated_summary)

print("\n========== REFERENCE SUMMARY ==========\n")
print(reference)

scores = calculate_rouge(reference, generated_summary)

print("\nROUGE Scores")
print(scores)