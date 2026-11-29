#!/bin/bash
# usage: data/yt/download.sh ID   (video-only, <=480p, h264 preferred), skips already-downloaded ids
cd /home/shrey/Documents/234-agent
ID=$1
[ -s data/yt/raw/$ID.mp4 ] && exit 0
export PATH=$PWD/tools/deno:$PATH
.venv/bin/python -m yt_dlp -q --no-warnings --no-progress --retries 5 --fragment-retries 5 --sleep-interval 1 --max-sleep-interval 3 \
  --ffmpeg-location "$(.venv/bin/python -c 'import imageio_ffmpeg;print(imageio_ffmpeg.get_ffmpeg_exe())')" \
  -f "bv[height<=480][vcodec^=avc1]/bv[height<=480]" --merge-output-format mp4 -o "data/yt/raw/$ID.%(ext)s" "https://www.youtube.com/watch?v=$ID" \
  >> data/yt/logs/$ID.log 2>&1 && echo "$ID ok" >> data/yt/logs/_done.txt || echo "$ID FAIL" >> data/yt/logs/_done.txt
