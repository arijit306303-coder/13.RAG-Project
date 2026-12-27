import requests
import os
import json
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed", json={
        "model": "bge-m3",
        "input": text_list
    })

    embeddigs = r.json()['embeddings']
    return embeddigs

jsons = os.listdir("jsons")
my_dict = []
chunk_id = 0

for file in jsons:
    print(f"Processing {file}...")
    with open(f"jsons/{file}") as f:
        content = json.load(f)

    texts = [c['text'] for c in content['chunks']]
    embeddings = create_embeddings(texts)

    for i, chunk in enumerate(content["chunks"]):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dict.append(chunk)

        # if(i==5): # Read 5 chunksfor now
        #     break
    break

# print(my_dict)        
print(f"Total chunks embedded: {len(my_dict)}")

df = pd.DataFrame.from_records(my_dict)
# print(df)

incoming_query = input("Ask a Question: ")
question_embedding = create_embeddings([incoming_query])[0]
# print(question_embedding)

# Find Similarities of question embedding with our embeddings
# print(np.vstack(df['embedding'].values))
# print(np.vstack(df['embedding'].shape))
similarity = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
print(similarity)
top_results = 3
max_index = similarity.argsort()[::-1][0: top_results]
print(max_index)
new_df = df.loc[max_index]
print(new_df[["title", "number", "text"]])
