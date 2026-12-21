#!/bin/sh
# usage: run.sh <proteomes.tar> <out.tsv> <threads>
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
[ -x "$here/bin/rootscale" ] || "$here/build.sh" >&2
exec "$here/bin/rootscale" "$1" "$2" "${3:-1}"
