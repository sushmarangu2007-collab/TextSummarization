from transformers import pipeline
from utils.dataset_loader import load_bbc_dataset

print("Loading FLAN-T5 model...")

summarizer = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

print("Model loaded successfully!")

articles, reference_summaries = load_bbc_dataset("business")

article = articles[0][:1800]

prompt = f"Summarize the following news article:\n\n{article}"

result = summarizer(
    prompt,
    max_new_tokens=120,
    do_sample=False
)

print("\n========== GENERATED SUMMARY ==========\n")
print(result[0]["generated_text"])

print("\n========== REFERENCE SUMMARY ==========\n")
print(reference_summaries[0])