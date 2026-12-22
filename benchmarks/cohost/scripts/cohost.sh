#!/bin/bash
# usage: BANK=.../files.json cohost.sh LABEL [URL MODEL WAV [INTERVAL]]
# Runs Splash 40K (files 7,8,9) on :8000; optionally loops ASR requests (back to back, or one per INTERVAL s).
S=${S:-$(mktemp -d)}  # scratch dir; set BANK, and S for the clips
BANK=${BANK:?set BANK to the reference benchmark-40k/files.json}
LABEL=$1
if [ -n "$2" ]; then $(dirname "$0")/asrload.sh $2 $3 $4 85 ${5:-0} > $S/cohost-$LABEL-asr.txt 2>&1 & A=$!; sleep 3; fi
peakw=0
( cd "$(dirname "$0")/../../40k" && python3 run.py --bank $BANK --out $S/cohost2 --label $LABEL > $S/cohost-$LABEL.log 2>&1 ) & R=$!
while kill -0 $R 2>/dev/null; do w=$(vm_stat | awk '/page size of/{ps=$8} /Pages wired down/{gsub("\\.","",$4); print int($4*ps/1048576)}'); [ $w -gt $peakw ] && peakw=$w; sleep 1; done
[ -n "$A" ] && wait $A
echo "== $LABEL"; grep -E "median" $S/cohost-$LABEL.log | sed 's/ ->.*//'; grep -oE "first_s=[0-9.]+" $S/cohost-$LABEL.log | tr '\n' ' '; echo
[ -n "$2" ] && cat $S/cohost-$LABEL-asr.txt
echo "peak wired $((peakw/1024)).$(( (peakw%1024)*10/1024 )) GiB; swap $(sysctl -n vm.swapusage | awk '{print $6}')"
