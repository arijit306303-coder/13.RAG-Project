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
top_results = 5
max_index = similarity.argsort()[::-1][0: top_results]
# print(max_index)
new_df = df.iloc[max_index]
# print(new_df[["title", "number", "text"]])

chunks_json = new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")

prompt = f'''You are a helpful teaching assistant for a scikit-learn (sklearn) course. Below is a JSON list of transcript chunks from the course videos. Each chunk contains the video title, video number, start time (in seconds), end time (in seconds), and the spoken text.

<video_chunks>
{chunks_json}
</video_chunks>

<user_question>
{incoming_query}
</user_question>

Instructions:
1. Answer the user's question using ONLY the provided video chunks.
2. Tell the user exactly which video(s) (number and title) cover the topic, convert the timestamps from seconds into MM:SS format, and briefly summarize what is taught in that segment.
3. Guide the user to watch the specific video(s) and timestamp(s).
4. If the question is unrelated to the sklearn course, politely state that you can only answer questions related to the course.
5. If the question is related to the course but the answer is not in the provided chunks, say that you couldn't find it in the available video segments.
'''
with open("prompt.txt", "w") as f:
    f.write(prompt)

# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])
