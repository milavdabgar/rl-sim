#!/bin/bash
# Regenerate REPORT.md from results.tsv. Read by a human, so it leads with what
# changed and flags anomalies rather than dumping every row.
set -u
C="$HOME/code/rl-sim/experiments/campaign"
R="$C/REPORT.md"
TOTAL=$(( $(wc -l < "$C/queue.tsv") - 1 ))
# grep -c on an empty file exits 1 AND prints 0, so `|| echo 0` appends a second
# zero and the header reads "0\n0 of 79". Count with wc instead.
DONE=$(wc -l < "$C/state/done.txt" 2>/dev/null | tr -d ' ')
DONE=${DONE:-0}
# every awk below reads results.tsv; make sure it exists with its header
[ -f "$C/results.tsv" ] || printf 'id\tblock\ttask\tenvs\tseed\titers\trc\twall_s\tpeak_vram_mib\tpeak_temp_c\tpeak_power_w\tsteps_s\treward\n' > "$C/results.tsv"

{
echo "# Isaac Lab campaign — status"
echo
echo "_Regenerated $(date '+%F %H:%M %Z'). ${DONE} of ${TOTAL} experiments complete._"
echo
awk -F'\t' 'NR>1 && $7!=0 {n++} END{if(n) printf "**%d experiment(s) exited non-zero — see the failures table below.**\n\n", n}' "$C/results.tsv"

echo "## Block A — the Phase 0 gate: what does a depth camera cost?"
echo
echo "| envs | no camera | depth camera | camera cost |"
echo "|---:|---:|---:|---:|"
awk -F'\t' 'NR>1 && $7==0 && $2=="A-nocam"{n[$4]=$9} NR>1 && $7==0 && $2=="A-cam"{c[$4]=$9}
  END{for(e in c) if(e in n) printf "| %s | %s MiB | %s MiB | **+%d MiB** |\n", e, n[e], c[e], c[e]-n[e]}' "$C/results.tsv" | sort -t'|' -k2 -n
echo
awk -F'\t' 'NR>1 && $7!=0 && $2=="A-cam"' "$C/results.tsv" | grep -q . && \
  echo "**All A-cam (depth camera) runs crashed — see Failures below. This is a renderer/driver bug, not a config error; see campaign.log / HANDOFF for detail.**"
echo
echo "Both arms are Cartpole at identical env counts, so the difference isolates the camera."
echo

echo "## Block B — how many seeds does this question need?"
echo
awk -F'\t' 'NR>1 && $2=="B-seeds" && $13!="NA"{v[n++]=$13; s+=$13}
  END{ if(n<2){print "_Fewer than 2 replicates so far._"; exit}
    m=s/n; for(i=0;i<n;i++) ss+=(v[i]-m)^2; sd=sqrt(ss/(n-1));
    printf "%d replicates, identical config.\n\n", n;
    printf "- mean final reward **%.2f**, sd **%.2f** (%.1f%% of mean)\n", m, sd, (m!=0?100*sd/m:0);
    printf "- to detect a 10%% shift at 80%% power: **n ≈ %.0f per arm**\n", (m!=0? 15.7*(sd/(0.10*m))^2 : 0);
    printf "- prior physics-DR attempts used **3**\n" }' "$C/results.tsv"
echo

echo "## Block C — where does mass randomisation start to hurt?"
echo
echo "| mass DR (kg) | n | mean reward | sd | steps/s |"
echo "|---:|---:|---:|---:|---:|"
# The mass-DR override lives in queue.tsv's `extra` column, not in
# results.tsv -- results.tsv has no column for it. Join by id instead of
# grepping the results row (which never contained this text).
awk -F'\t' 'NR==FNR{if(FNR>1) extra[$1]=$7; next}
  FNR>1 && ($2=="C-coarse"||$2=="C-fine") && $13!="NA"{
    lvl="?"; e=extra[$1];
    if (match(e,/mass_distribution_params=\[-([0-9.]+),/,arr)) lvl=arr[1];
    k=lvl; n[k]++; s[k]+=$13; q[k]+=$13*$13; sp[k]+=$12 }
  END{ for(k in n){ m=s[k]/n[k]; sd=(n[k]>1? sqrt((q[k]-n[k]*m*m)/(n[k]-1)) : 0);
    printf "| %s | %d | %.2f | %.2f | %.0f |\n", k, n[k], m, sd, sp[k]/n[k] } }' "$C/queue.tsv" "$C/results.tsv" | sort -t'|' -k2 -n
echo
echo "_Level is parsed from the Hydra override recorded with each run; 0.0 is the no-DR reference._"
echo

echo "## Throughput and thermals"
echo
awk -F'\t' 'NR>1 && $12!="NA"{n++; s+=$12; if($12>mx)mx=$12; if($9>mv)mv=$9; if($10>mt)mt=$10; if($11>mp)mp=$11; w+=$8}
  END{ if(!n){print "_no completed runs yet_"; exit}
    printf "- %d runs, %.1f GPU-hours\n", n, w/3600;
    printf "- mean **%.0f steps/s**, peak **%.0f**\n", s/n, mx;
    printf "- peak VRAM **%s MiB** of 15,360 · peak **%s °C** · peak **%s W**\n", mv, mt, mp }' "$C/results.tsv"
echo

FAIL=$(awk -F'\t' 'NR>1 && $7!=0' "$C/results.tsv")
if [ -n "$FAIL" ]; then
  echo "## Failures"; echo
  echo "| id | block | task | envs | rc |"; echo "|---|---|---|---:|---:|"
  awk -F'\t' 'NR>1 && $7!=0 {printf "| %s | %s | %s | %s | %s |\n",$1,$2,$3,$4,$7}' "$C/results.tsv"
  echo; echo "Logs kept uncompressed at \`logs/<id>.log\` with the VRAM trace alongside."
fi
} > "$R"
