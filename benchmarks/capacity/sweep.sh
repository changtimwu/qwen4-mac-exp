#!/bin/zsh
# Sweep session counts; stop after two failures in a row.
cd $(dirname $0)
fails=0
for n in $@; do
  out=$(python3 -I sim.py --segments ${SEGMENTS:?set SEGMENTS=path/to/segments.json} --sessions $n --asr-url ${ASR:-http://127.0.0.1:8080} --asr-model ${ASR_MODEL:-qwen3-coreml} --duration 300 --out results/$LABEL-n$n.json)
  echo "$out"
  if echo "$out" | grep -q '"pass": true'; then fails=0; else fails=$((fails+1)); fi
  [ $fails -ge 2 ] && break
done
