import pandas as pd


df = pd.read_csv("IMDB-Dataset.csv", encoding='latin-1')

print("HEAD: ", df.head())
print("SHAPE: ", df.shape)
print("DESCRIBE: ", df.describe())
print("FIRST: ", df.first)

def get_data():
    return df

if __name__ == "__main__":
    df = get_data()