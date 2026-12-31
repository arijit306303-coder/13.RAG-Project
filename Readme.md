# Video RAG Assistant

### A Retrieval-Augmented Generation System for Educational Video Question Answering

Video RAG Assistant is a Python-based RAG project that allows users to ask questions about educational videos and receive AI-generated answers based on their transcripts.

## How It Works

1. **Video to Audio:** Extracts audio from educational videos using FFmpeg.
2. **Audio to Text:** Transcribes audio into text with timestamps.
3. **Text Processing:** Processes transcript data into manageable chunks.
4. **Embedding Generation:** Generates embeddings using the BGE-M3 model through Ollama.
5. **Information Retrieval:** Retrieves relevant transcript chunks using cosine similarity.
6. **Answer Generation:** Uses an LLM to generate answers based on the retrieved context.

## Tech Stack

- Python
- FFmpeg
- Groq API
- Whisper
- Ollama
- BGE-M3
- NumPy
- Pandas
- Scikit-learn
- Joblib

## Getting Started

**1. Clone the repository**

```bash
git clone https://github.com/arijit306303-coder/video-rag-assistant.git
cd video-rag-assistant
```

**2. Install dependencies**

```bash
pip install -r requirements.txt
```

**3. Configure your API key**

Create a `.env` file by copying the example file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Add your Groq API key to the `.env` file:

```env
GROQ_API_KEY=your_groq_api_key
```


**4. Run the project**

Execute the Python scripts in the following order:

1. `video_to_mp3.py`
2. `mp3_to_json.py`
3. `merge_chunks.py`
4. `preprosses_json.py`
5. `prosses_incoming.py`

## Future Improvements

- Develop a web-based interface.
- Improve retrieval accuracy.
- Support multiple video collections.
- Add direct video playback from timestamps.

## Author

**Arijit Dash**

GitHub: [@arijit306303-coder](https://github.com/arijit306303-coder)
