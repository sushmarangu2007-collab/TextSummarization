from transformers import pipeline
from utils.dataset_loader import load_bbc_dataset

print("Loading T5 model...")

summarizer = pipeline(
    "summarization",
    model="t5-small"
)

print("Model loaded successfully!")

# Load dataset
articles, reference_summaries = load_bbc_dataset("business")

article = articles[0]

# T5 requires a "summarize:" prefix
input_text = "summarize: " + article[:1800]

generated_summary = summarizer(
    input_text,
    max_length=130,
    min_length=30,
    do_sample=False
)

print("\n========== GENERATED SUMMARY ==========\n")
print(generated_summary[0]["summary_text"])

print("\n========== REFERENCE SUMMARY ==========\n")
print(reference_summaries[0])