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
    })

    embeddigs = r.json()['embeddings']
    return embeddigs

load_dotenv()

client = OpenAI(
    base_url = "https://api.groq.com/openai/v1",
    api_key = os.getenv("GROQ_API_KEY"),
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

system_prompt = f'''You are a helpful teaching assistant for a scikit-learn (sklearn) course. The user will provide a JSON list of transcript chunks from the course videos (each containing video title, video number, start time in seconds, end time in seconds, and spoken text) along with a question.

Instructions:
1. Answer the user's question using ONLY the provided video chunks.
2. Tell the user exactly which video(s) (number and title) cover the topic, convert the timestamps from seconds into MM:SS format, and briefly summarize what is taught in that segment.
3. Guide the user to watch the specific video(s) and timestamp(s).
4. If the question is unrelated to the sklearn course, politely state that you can only answer questions related to the course.
5. If the question is related to the course but the answer is not in the provided chunks, say that you couldn't find it in the available video segments. '''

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

# for index, item in new_df.iterrows():
#     print(index, item["title"], item["number"], item["text"], item["start"], item["end"])
