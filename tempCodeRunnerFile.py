import requests
import os
import json
import pandas as pd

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
    embeddings = create_embeddings(texts
                                   )
    for i, chunk in enumerate(content["chunks"]):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dict.append(chunk)
        # print(chunk)
    break

# print(my_dict)        
print(f"Total chunks embedded: {len(my_dict)}")

df = pd.DataFrame.from_records(my_dict)
print(df)
