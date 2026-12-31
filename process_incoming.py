import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import joblib
import requests
import os
from dotenv import load_dotenv
from openai import OpenAI

def create_embeddings(text_list):
    r = requests.post("http://localhost:11434/api/embed",
    json={
        "model": "bge-m3",
        "input": text_list
    },timeout = 60
    )
    r.raise_for_status()
    payload = r.json()
    if "embeddings" not in payload:
        raise ValueError(f"Unexpected Ollama response keys: {list(payload.keys())}")
    return payload["embeddings"]

load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
if not groq_api_key:
    raise RuntimeError("GROQ_API_KEY is missing from environment/.env")

client = OpenAI(
    base_url = "https://api.groq.com/openai/v1",
    api_key = groq_api_key
)
def inference(system_prompt, user_prompt):
    response = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ],
        max_tokens=1024,
    )
    return response.choices[0].message.content




df = joblib.load('embeddings.joblib').reset_index(drop=True)
if df.empty:
    raise ValueError("embeddings.joblib is empty")

incoming_query = input("Ask a Question: ")
question_embedding = create_embeddings([incoming_query])[0]

# Find Similarities of question embedding with our embeddings
similarity = cosine_similarity(np.vstack(df['embedding']), [question_embedding]).flatten()
# print(similarity)
top_results = 5
max_index = similarity.argsort()[::-1][0: top_results]

new_df = df.iloc[max_index]

chunks_json = new_df[["title", "number", "start", "end", "text"]].to_json(orient="records")

system_prompt = """You are a helpful teaching assistant.
You will receive a JSON list of transcript chunks from videos (each with title, number, start, end in seconds, and text) inside <video_chunks> and a question inside <user_question>.

Rules:
1. Answer using ONLY the facts inside <video_chunks>. Do not use outside knowledge.
2. Cite the video number, title, and timestamp range in MM:SS format not in seconds (round seconds to the nearest integer before converting). Briefly summarize what that segment teaches and tell the user where to watch.
3. Minor speech-to-text typos may appear in the transcript; interpret them using surrounding chunk context only.
4. If the question has multiple parts, answer every part supported by the chunks and clearly state which parts were not found in the retrieved segments.
5. If the question is unrelated to the videos in the provided chunks, politely state that you can only answer questions about the available video transcripts.
6. If the question is about the videos but none of the provided chunks contain the answer, state that it could not be found in the available video segments."""

user_prompt = f"""<video_chunks>
{chunks_json}
</video_chunks>

<user_question>
{incoming_query}
</user_question>"""

prompt = f"=== SYSTEM PROMPT ===\n{system_prompt}\n\n=== USER PROMPT ===\n{user_prompt}"

with open("prompt.txt", "w", encoding="utf-8") as f:
    f.write(prompt)

response = inference(system_prompt, user_prompt)
print(response)

with open("response.txt", "w", encoding="utf-8") as f:
    f.write(response)


