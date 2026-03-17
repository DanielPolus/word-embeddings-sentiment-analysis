import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from embeddings import load_glove

embeddings = load_glove('glove/dolma_300_2024_1.2M.100_combined.txt')

# Words are divided by groups. YOu can add your own here
word_groups = {
    'positive': ['excellent', 'wonderful', 'brilliant', 'amazing', 'perfect', 'fantastic', 'superb', 'great'],
    'negative': ['terrible', 'awful', 'horrible', 'dreadful', 'boring', 'disappointing', 'waste', 'worst'],
    'neutral':  ['movie', 'film', 'actor', 'director', 'scene', 'story', 'plot', 'character'],
    'emotions': ['love', 'hate', 'enjoy', 'fear', 'laugh', 'cry', 'smile', 'angry'],
}

colors = {
    'positive': '#2ecc71', # green
    'negative': '#e74c3c', # red
    'neutral':  '#3498db', # blue
    'emotions': '#f39c12', # orange
}

words = []
vectors = []
group_labels = []

for group, group_words in word_groups.items():
    for word in group_words:
        if word in embeddings:
            words.append(word)
            vectors.append(embeddings[word])
            group_labels.append(group)

# t-SNE from 300D to 2D
vectors_matrix = np.array(vectors)
tsne = TSNE(n_components=2, perplexity=5, random_state=42)
reduced = tsne.fit_transform(vectors_matrix)

#graph

plt.figure(figsize=(12, 8))

for group in word_groups.keys():
    indices = [i for i, g in enumerate(group_labels) if g == group]
    x = reduced[indices, 0]
    y = reduced[indices, 1]

    plt.scatter(x, y, c=colors[group], label=group, s=100)

    for i, idx in enumerate(indices):
        plt.annotate(words[idx], (x[i], y[i]),
                     fontsize=9,
                     xytext=(5, 5),
                     textcoords='offset points')

plt.title('Word Embeddings — t-SNE visualization', fontsize=14)
plt.legend()
plt.tight_layout()
plt.savefig('tsne_words.png', dpi=150)
plt.show()
