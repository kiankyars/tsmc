#!/bin/zsh
# mkfilm.sh FOLDER OUT [CRF] [JOBS] : from finished frames (FOLDER/work/stable) to the film with sound. Processor only.
S=/Users/kian/Developer/tsmc/work/resume/tools; cd ${1:?folder} || exit 1; o=${2:?out}
PY=/Users/kian/Developer/tsmc/.venv/bin/python
$PY $S/director/scan.py . 2>&1 | tail -14
$PY -m post.sound --out work/sound.wav 2>&1 | tail -3
$PY -m post.assemble --final --audio work/sound.wav --out $o --jobs ${4:-5} --crf ${3:-17} 2>&1 | tail -3
$PY -m post.flash $o 2>&1 | tail -6
ls -la $o
