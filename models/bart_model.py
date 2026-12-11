from transformers import pipeline
from utils.dataset_loader import load_bbc_dataset

print("Loading BART model...")

summarizer = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

print("Model loaded successfully!")

# Load BBC dataset
articles, reference_summaries = load_bbc_dataset("business")

# Select the first article
article = articles[0]

# Generate summary
generated_summary = summarizer(
    article,
    max_length=130,
    min_length=30,
    do_sample=False
)

print("\n========== GENERATED SUMMARY ==========\n")
print(generated_summary[0]["summary_text"])

print("\n========== REFERENCE SUMMARY ==========\n")
print(reference_summaries[0])
from utils.evaluation import calculate_rouge

scores = calculate_rouge(
    reference_summaries[0],
    generated_summary[0]["summary_text"]
)

print("\nROUGE Scores")
print(scores)