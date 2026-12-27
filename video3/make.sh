#!/bin/bash
# Builds the film from the picked voice takes: data, sound, frames, final file. ./make.sh [from to] renders only that time range again.
set -eo pipefail; cd "$(dirname "$0")"; V=../video2/voice_test
../.venv/bin/python script.py > /dev/null; ../.venv/bin/python build_data.py
$V/.venv-caramel/bin/python audio.py &
A=$!
if [ -n "$1" ]; then node render.mjs film "$1" "$2"; else rm -rf parts; node render.mjs film; fi
wait $A
ls parts/*.mp4 | sort | sed "s#^#file '$PWD/#;s#\$#'#" > parts/list.txt
ffmpeg -y -v error -f concat -safe 0 -i parts/list.txt -i mix.wav -c:v libx264 -crf 19 -preset slow -pix_fmt yuv420p -c:a aac -b:a 224k -movflags +faststart -shortest ../loops-rebuild-the-guard.mp4
../.venv/bin/python - <<'P'
import json
D = json.load(open('data/film.json')); st = lambda t: f'{int(t//3600):02d}:{int(t//60%60):02d}:{int(t%60):02d},{int(t*1000%1000):03d}'
open('../loops-rebuild-the-guard.srt', 'w').write('\n'.join(f"{i+1}\n{st(l['t'])} --> {st(l['t']+l['dur']+.2)}\n{l['text']}\n" for i, l in enumerate(D['lines'])))
P
ffprobe -v error -show_entries format=duration,size -of compact ../loops-rebuild-the-guard.mp4
