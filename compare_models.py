import pandas as pd
from rouge_score import rouge_scorer

from utils.dataset_loader import load_bbc_dataset
from transformers import pipeline
from summarizer import Summarizer

# Load dataset
articles, reference_summaries = load_bbc_dataset("business")

article = articles[0]
reference = reference_summaries[0]

scorer = rouge_scorer.RougeScorer(
    ['rouge1', 'rouge2', 'rougeL'],
    use_stemmer=True
)

results = []

# ---------- BART ----------
bart = pipeline(
    "summarization",
    model="facebook/bart-large-cnn"
)

bart_summary = bart(article, max_length=60, min_length=20, do_sample=False)[0]["summary_text"]

score = scorer.score(reference, bart_summary)

results.append([
    "BART",
    score["rouge1"].fmeasure,
    score["rouge2"].fmeasure,
    score["rougeL"].fmeasure
])

# ---------- T5 ----------
t5 = pipeline(
    "summarization",
    model="t5-small"
)

t5_summary = t5(
    "summarize: " + article[:450],
    max_length=60,
    min_length=20,
    do_sample=False
)[0]["summary_text"]

score = scorer.score(reference, t5_summary)

results.append([
    "T5",
    score["rouge1"].fmeasure,
    score["rouge2"].fmeasure,
    score["rougeL"].fmeasure
])
# ---------- FLAN-T5 ----------
flan = pipeline(
    "text2text-generation",
    model="google/flan-t5-base"
)

flan_summary = flan(
    "Summarize: " + article[:450],
    max_length=60,
    do_sample=False
)[0]["generated_text"]

score = scorer.score(reference, flan_summary)

results.append([
    "FLAN-T5",
    score["rouge1"].fmeasure,
    score["rouge2"].fmeasure,
    score["rougeL"].fmeasure
])
# ---------- GPT ----------
# gpt = pipeline(
#     "text-generation",
#     model="distilgpt2"
# )
#
# prompt = "Summarize the following text:\n\n" + article[:400] + "\n\nSummary:"
#
# gpt_output = gpt(
#     prompt,
#     max_new_tokens=60,
#     do_sample=False
# )[0]["generated_text"]
#
# gpt_summary = gpt_output.split("Summary:")[-1].strip()
#
# score = scorer.score(reference, gpt_summary)
#
# results.append([
#     "GPT",
#     score["rouge1"].fmeasure,
#     score["rouge2"].fmeasure,
#     score["rougeL"].fmeasure
# ])
# ---------- BERT ----------
bert_model = Summarizer()

bert_summary = bert_model(article, num_sentences=3)

score = scorer.score(reference, bert_summary)

results.append([
    "BERT",
    score["rouge1"].fmeasure,
    score["rouge2"].fmeasure,
    score["rougeL"].fmeasure
])
# ===================== LLAMA =====================

# ===================== LLAMA =====================

print("Loading Llama...")

llama = pipeline(
    "text-generation",
    model="TinyLlama/TinyLlama-1.1B-Chat-v1.0"
)

prompt = f"""
Summarize the following article in 3-4 sentences.

Article:
{article}

Summary:
"""

output = llama(
    prompt,
    max_new_tokens=120,
    do_sample=False
)

llama_summary = output[0]["generated_text"].split("Summary:")[-1].strip()

print("\n========== LLAMA SUMMARY ==========\n")
print(llama_summary)

score = scorer.score(reference, llama_summary)

results.append([
    "Llama",
    score["rouge1"].fmeasure,
    score["rouge2"].fmeasure,
    score["rougeL"].fmeasure
])
df = pd.DataFrame(
    results,
    columns=["Model", "ROUGE-1", "ROUGE-2", "ROUGE-L"]
)

df.to_csv("results/results.csv", index=False)

print(df.to_string(index=False))
