#!/bin/bash
# usage: asrload.sh URL MODEL WAV SECONDS [INTERVAL]
# Sends requests back to back, or one every INTERVAL seconds (paced), and samples GPU utilization.
URL=$1; MODEL=$2; WAV=$3; DUR=$4; IV=${5:-0}; OUT=$(mktemp -d)
end=$((SECONDS+DUR))
( while [ $SECONDS -lt $end ]; do t0=$(python3 -c 'import time;print(time.time())')
    curl -s -o /dev/null -w "%{http_code} %{time_total}\n" $URL/v1/audio/transcriptions -F file=@$WAV -F model=$MODEL >> $OUT/lat
    if [ "$IV" != 0 ]; then python3 -c "import time; d=$IV-(time.time()-$t0); time.sleep(max(0,d))"; fi
  done ) &
L=$!
while kill -0 $L 2>/dev/null; do ioreg -r -d 1 -c IOAccelerator | grep -o '"Device Utilization %"=[0-9]*' | cut -d= -f2 >> $OUT/gpu; sleep 0.5; done
python3 - $OUT <<'PY'
import sys,statistics as st
d=sys.argv[1]; lat=[l.split() for l in open(d+'/lat') if l.strip()]; g=[int(x) for x in open(d+'/gpu') if x.strip()]
ok=[float(t) for c,t in lat if c=='200']
print("requests %d ok %d | latency median %.2fs min %.2fs max %.2fs | GPU util mean %.0f%% max %d%%" % (len(lat),len(ok),st.median(ok),min(ok),max(ok),st.mean(g),max(g)))
PY
