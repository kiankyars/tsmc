#!/bin/zsh
# aux_loop.sh SHOT A-B : half-size motion vectors for post.steady, repeated until complete
cd /Users/kian/Developer/tsmc
for i in {1..12}; do
  /Users/kian/Developer/tsmc/.venv/bin/python -m fab.cli aux $1 --frames=$2 --scale 0.5 --out /Users/kian/Developer/tsmc/work/aux_steady/$1 &
  p=$!
  while kill -0 $p 2>/dev/null; do [[ -f work/locks/want/$p ]] && grep -q running work/locks/want/$p && printf preview >| work/locks/want/$p; sleep 1; done
  wait $p; r=$?; echo "$1 $2 round $i exit $r"; [[ $r == 0 ]] && break; [[ $r == 75 ]] || break
done
