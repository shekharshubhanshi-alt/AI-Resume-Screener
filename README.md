# AI-Powered Resume Screening System

A simple **Python-based system** to rank resumes against a job description using **NLP and machine learning**.

This project simulates how HR teams can **shortlist candidates faster** by automatically analyzing and scoring resumes.

## Features
- Load multiple resumes (TXT format) from a folder
- Preprocess text: lowercase, remove punctuation, remove stopwords
- Use **TF-IDF vectorization** and **cosine similarity** to score resumes
- Rank resumes and save results in a CSV file
- Supports **200+ resumes**, scalable

## Technologies
- Python 3.x
- NLTK (tokenization, stopword removal)
- scikit-learn (TF-IDF, cosine similarity)
- pandas (data handling)

## How to Run
1. Clone the repository or download the files.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
