from transformers import pipeline
from utils.dataset_loader import load_bbc_dataset
from utils.evaluation import calculate_rouge

print("Loading Llama model...")

summarizer = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)

articles, reference_summaries = load_bbc_dataset("business")

article = articles[0]
reference = reference_summaries[0]

prompt = f"""
Summarize the following article in 3-4 sentences.

Article:
{article}

Summary:
"""

output = summarizer(
    prompt,
    max_new_tokens=120,
    do_sample=False
)

generated_summary = output[0]["generated_text"].split("Summary:")[-1].strip()

print("\n========== GENERATED SUMMARY ==========\n")
print(generated_summary)

print("\n========== REFERENCE SUMMARY ==========\n")
print(reference)

scores = calculate_rouge(reference, generated_summary)

print("\nROUGE Scores")
print(scores)