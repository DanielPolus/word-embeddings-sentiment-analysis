import numpy as np

def load_glove(path):
    embeddings = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.split()
            word = line[0]
            line = line[1:]
            arr = np.array(line, dtype=float)
            embeddings[word] = arr

        # print(len(embeddings))
        # print(embeddings['good'])
        # print(embeddings['good'].shape)
    return embeddings

def get_review_vector(review, embeddings):
    review = review.split()
    temp = []
    for words in review:
        if words in embeddings:
            arr = embeddings[words]
            temp.append(arr)
    if not temp:
        return np.zeros(300)
    return np.mean(temp, axis=0)