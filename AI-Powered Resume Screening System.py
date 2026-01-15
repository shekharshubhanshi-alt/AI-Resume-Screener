# AI-Powered Resume Screening System
# Simple Python script to rank resumes against a job description

import os
import string
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import nltk

# download nltk stuff if not already
nltk.download('punkt')
nltk.download('stopwords')

stop_words = set(stopwords.words('english'))

# ----------------------------helper function to clean text----------------------------

def clean_text(txt):
    txt = txt.lower()
    txt = txt.translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(txt)
    return ' '.join([w for w in tokens if w not in stop_words])

# ----------------------------load resumes from folder----------------------------

resumes_folder = 'resumes'
resumes = []
res_names = []

for file in os.listdir(resumes_folder):
    if file.endswith('.txt'):
        with open(os.path.join(resumes_folder, file), 'r', encoding='utf-8') as f:
            text = f.read()
            resumes.append(clean_text(text))
            res_names.append(file)

# ---------------------------- example job description ----------------------------

job_desc = """
Looking for a Data Scientist with experience in Python, machine learning,
NLP, and data analysis. Should be able to handle text processing and build ML models.
"""
job_clean = clean_text(job_desc)

# ----------------------------TF-IDF + cosine similarity----------------------------

vectorizer = TfidfVectorizer()
all_texts = resumes + [job_clean]
tfidf = vectorizer.fit_transform(all_texts)

job_vec = tfidf[-1]
resume_vecs = tfidf[:-1]

scores = cosine_similarity(resume_vecs, job_vec).flatten()

# ----------------------------rank resumes----------------------------

ranked_idx = scores.argsort()[::-1]  # descending order
ranked = [(res_names[i], scores[i]) for i in ranked_idx]

# ---------------------------- show top 10----------------------------

print("Top resumes:")
for rname, sc in ranked[:10]:
    print(f"{rname}: {sc:.2f}")

# save all results

import pandas as pd
df = pd.DataFrame(ranked, columns=['Resume', 'Score'])
df.to_csv('ranked_resumes.csv', index=False)
print("\nAll ranked resumes saved to 'ranked_resumes.csv'")
