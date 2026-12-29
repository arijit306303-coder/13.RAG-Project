# converts videos to mp3

import os
import subprocess

files = os.listdir('videos')
for file in files:
    # print(file)
    video_number = file.split('.')[0].split(' - ')[1].split('v')[1]
    # if len(video_number) == 1:
    #     video_number = "0" + video_number

    video_number = video_number.zfill(2)
    file_name = file.split(' - ')[0]
    print(video_number, file_name)
    subprocess.run(["ffmpeg", "-y","-i", f"videos/{file}", f"audios/{video_number}_{file_name}.mp3"])
    