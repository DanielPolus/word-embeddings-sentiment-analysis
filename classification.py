from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from embeddings import load_glove, get_review_vector
from preprocessing import get_clean_data
import numpy as np

df = get_clean_data()
embeddings = load_glove('glove/dolma_300_2024_1.2M.100_combined.txt')


le = LabelEncoder()
y = le.fit_transform(df['sentiment'])
X = np.vstack(df['clean_text'].apply(lambda review: get_review_vector(review, embeddings)))

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print(classification_report(y_test, y_pred, target_names=le.classes_))
