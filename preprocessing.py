import re
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from data_exploration import get_data
from bs4 import BeautifulSoup


stop_words = set(stopwords.words('english'))
negations = {'not', 'no', 'nor', 'never', "wasn't", "isn't", "didn't",
             "doesn't", "don't", "won't", "wouldn't", "couldn't", "shouldn't"}
# stop_words = stop_words - negations
lemmatizer = WordNetLemmatizer()

def preprocess(text):
    text = BeautifulSoup(text, 'html.parser').get_text()
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    words = text.split()
    words = [lemmatizer.lemmatize(w) for w in words if w not in stop_words]
    return ' '.join(words)

def get_clean_data():
    df = get_data()
    df['clean_text'] = df['review'].apply(preprocess)
    return df


if __name__ == "__main__":
    df = get_clean_data()
