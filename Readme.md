# How to use this RAG AI Teaching assistant
## step 1 - Collect your videos
Move all your video files to videos folder.

## step 2 - Convert to mp3
By running video_to_mp3 convert all videos to audio.

## step 3 - Convert mp3 to json
Run mp3_to_json so all mp3s convert to json.

## step 4 - Convert json files to vector
Use the preprocess_json file to convert the json files to a dataframe with Embedding and save as a joblib pickle.

## step 5 - Generate prompt and feed to LLM 
Read the joblib file and load it into the memory. Then create a relevant prompt as the user query and feed it to the LLm.