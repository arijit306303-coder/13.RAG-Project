import requests
import os
import json
import pandas as pd
import joblib

def create_embeddings(text_list):

    all_embeddings = []

    for i in range(0, len(text_list), 8):
        batch = text_list[i:i+8]

        r = requests.post("http://localhost:11434/api/embed",
        json={
            "model": "bge-m3",
            "input": batch
        }, timeout=300
        )
        response = r.json()
        if 'embeddings' not in response:
            raise Exception(f"Ollama API Error: {response}")

        all_embeddings.extend(response['embeddings'])
    return all_embeddings


jsons = os.listdir("newjsons")
my_dict = []
chunk_id = 0

for file in jsons:
    if not file.endswith(".json"):
        continue
    print(f"Processing {file}...")
    with open(f"newjsons/{file}", encoding='utf-8') as f:
        content = json.load(f)

    texts = [c['text'] for c in content['chunks']]
    embeddings = create_embeddings(texts)

    for i, chunk in enumerate(content["chunks"]):
        chunk['chunk_id'] = chunk_id
        chunk['embedding'] = embeddings[i]
        chunk_id += 1
        my_dict.append(chunk)


# print(my_dict)        
print(f"Total chunks embedded: {len(my_dict)}")

df = pd.DataFrame.from_records(my_dict)
# Save this dataframe 
joblib.dump(df, 'embeddings.joblib')

print('Your file created')


