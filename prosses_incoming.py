import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import requests

def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed",
    json={
        "model": "bge-m3",
        "input": text_list
    })

    embeddigs = r.json()['embeddings']
    return embeddigs

df = joblib.load('embeddings.joblib')

incoming_query = input("Ask a Question: ")
question_embedding = create_embeddings([incoming_query])[0]
# print(question_embedding)

# Find Similarities of question embedding with our embeddings
similarity = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
print(similarity)
top_results = 3
max_index = similarity.argsort()[::-1][0: top_results]
print(max_index)
new_df = df.iloc[max_index]
print(new_df[["title", "number", "text"]])
