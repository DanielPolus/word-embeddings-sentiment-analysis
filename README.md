# Word Embeddings — Sentiment Analysis

Sentiment analysis on 50,000 IMDB reviews using **GloVe word embeddings** instead of TF-IDF.  
Each review is represented as an average of its word vectors, then classified with Logistic Regression.

---

## Results

| Approach | F1-score |
|---|---|
| TF-IDF (previous project) | 0.888 |
| GloVe embeddings (this project) | 0.84 |

GloVe scores lower than TF-IDF — and that's the interesting part. Embeddings understand semantic similarity (synonyms, related words), but averaging 200+ word vectors introduces noise: neutral words dilute the signal from emotional ones. TF-IDF naturally filters this noise by down-weighting frequent, uninformative words.

Neither approach understands context — that's a problem for transformers.

---

## t-SNE Visualization

Words projected from 300 dimensions down to 2 using t-SNE.  
Similar words cluster together — positive words (green) group on the left, negative (red) on the bottom right, film-related neutral words (blue) at the top.

![t-SNE](tsne_words.png)

One interesting observation: `waste` ended up far from other negative words. In real text, it frequently appears in neutral contexts ("waste of time", "waste management"), so its vector drifted toward the neutral zone. This shows both the strength and the limitation of embeddings — a word's vector reflects *all* its contexts, not just the sentiment-related ones.

---

## Dataset & Embeddings

**Dataset:** [IMDB Movie Reviews — Kaggle](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) — 50,000 reviews, perfectly balanced (25k / 25k)

**Embeddings:** [GloVe Dolma 2024](https://nlp.stanford.edu/projects/glove) — 1.2M vocab, 300-dimensional vectors

---

## Pipeline

```
Raw review
   ↓ remove HTML tags (BeautifulSoup)
   ↓ lowercase + remove punctuation
   ↓ remove stopwords (keeping negations)
   ↓ lemmatization (NLTK)
   ↓ average GloVe vectors for all words → one 300-dim vector per review
   ↓ Logistic Regression
Positive / Negative
```

---

## Project Structure

```
word-embeddings-sentiment-analysis/
├── README.md
├── .gitignore
├── requirements.txt
├── data_exploration.py     ← load & inspect the dataset
├── preprocessing.py        ← text cleaning pipeline
├── embeddings.py           ← load GloVe + average vectors per review
├── classification.py       ← Logistic Regression + evaluation
└── visualization.py        ← t-SNE word clusters
```

---

## How to Run

```bash
pip install -r requirements.txt
python classification.py
python visualization.py
```

On first run, add to `preprocessing.py`:
```python
nltk.download('stopwords')
nltk.download('wordnet')
```

Download GloVe embeddings from [nlp.stanford.edu/projects/glove](https://nlp.stanford.edu/projects/glove) and place the file in `glove/`.

---

## Tech Stack

- Python 3.9
- scikit-learn
- NLTK
- NumPy
- BeautifulSoup4
- matplotlib
