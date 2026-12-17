import os
from groq import Groq
import json
from dotenv import load_dotenv
import time

# Load variables from the .env file
load_dotenv()

# Initialize the Groq client
client = Groq()

audios = os.listdir("audios")

for audio in audios:
    if not audio.endswith(".mp3"):
         continue # ignour non mp3 files (if any)
    
    try:
        number = audio.split('_')[0]
        titel = audio.split('_')[1].split('.')[0].strip()
        # print(number, titel)
        file_path = os.path.join("audios", audio)

        with open(file_path, "rb") as file:
            result = client.audio.translations.create(
                file=(audio, file),
                model="whisper-large-v3",
                response_format="verbose_json"
            )
        
        # Convert the Pydantic response object to a standard Python dictionary
        result_dict = result.model_dump()

        chunks = []

        for segment in result_dict.get('segments', []):
            chunks.append({
                "number": number,
                "title": titel,
                "start": segment["start"],
                "end": segment["end"],
                "text": segment["text"]
            })

        # print(chunks)

        # Save each audio's chunks into it's own json file
        output_path = os.path.join("json", f"{number}_{titel}.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, ensure_ascii=False, indent=4)

        print(f"Saved: {output_path}")
        time.sleep(2) 

    except Exception as e:
        print(f"Failed on {audio}: {e}")        
    

