#!/bin/sh
# Compile the single executable used by run.sh; translation units build in parallel.
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
if [ -z "${CXX:-}" ]; then
    if [ -x /opt/nbb-agent-env/bin/g++ ]; then CXX=/opt/nbb-agent-env/bin/g++; else CXX=g++; fi
fi
mkdir -p "$here/bin"
flags="-std=c++17 -O3 -fno-math-errno -Wall -Wextra -pthread"
pids=""
for f in input scoring search align infer profile util main; do
    "$CXX" $flags -c "$here/src/$f.cpp" -o "$here/bin/$f.o" &
    pids="$pids $!"
done
for p in $pids; do wait "$p"; done
"$CXX" -pthread -static-libstdc++ -static-libgcc -o "$here/bin/rootscale" "$here"/bin/*.o
rm -f "$here"/bin/*.o
