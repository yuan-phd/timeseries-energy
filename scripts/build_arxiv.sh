#!/bin/bash
# Build the arXiv source package and test-compile it in a clean temporary directory.
#
#   scripts/build_arxiv.sh
#
# Package (paper/arxiv_submission.tar.gz, and paper/arxiv_test.zip with the same files for Overleaf;
# both git-ignored): paper/main.tex with
# \pdfoutput=1 prepended, the section files it inputs (related_work.tex, ai_statement.tex, generated/*.tex), the figures
# (figures/*.pdf) and main.bbl. All LaTeX packages used are standard TeX Live packages, so no
# style file is included. No scripts, data or result files.
#
# main.bbl is produced from paper/refs.bib with pdflatex + bibtex in a scratch copy.
# Test compile: pdflatex (TeX Live) three times on the extracted package, without bibtex, as arXiv
# does. pdflatex is taken from PATH, or from the Docker image $TEXLIVE_IMAGE when the Docker
# daemon is running. Prints the page count and compares it with paper/main.pdf.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT=$(pwd)
OUT="$ROOT/paper/arxiv_submission.tar.gz"
ZIP="$ROOT/paper/arxiv_test.zip"
TEXLIVE_IMAGE=${TEXLIVE_IMAGE:-texlive/texlive:latest}

if command -v pdflatex >/dev/null 2>&1; then
  ENGINE=local
elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
  ENGINE=docker
else
  echo "build_arxiv: no pdflatex on PATH and no running Docker daemon; install TeX Live or start Docker" >&2
  exit 2
fi
run_tex() {  # run_tex <dir> <command...>
  local dir=$1; shift
  if [ "$ENGINE" = local ]; then (cd "$dir" && "$@")
  else docker run --rm -v "$dir":/work -w /work "$TEXLIVE_IMAGE" "$@"; fi
}

STAGE=$(mktemp -d); TEST=$(mktemp -d)
trap 'rm -rf "$STAGE" "$TEST"' EXIT

# 1. stage the sources
mkdir -p "$STAGE/generated" "$STAGE/figures"
{ echo '\pdfoutput=1 % arXiv: PDF output'; cat paper/main.tex; } > "$STAGE/main.tex"
cp paper/related_work.tex paper/ai_statement.tex "$STAGE/"
cp paper/generated/*.tex "$STAGE/generated/"
cp paper/figures/*.pdf "$STAGE/figures/"

# 2. main.bbl from refs.bib (bibtex run in a scratch copy; only the .bbl enters the package)
BIB=$(mktemp -d); cp -R "$STAGE"/. "$BIB/"; cp paper/refs.bib "$BIB/"
run_tex "$BIB" pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null
run_tex "$BIB" bibtex main >/dev/null
cp "$BIB/main.bbl" "$STAGE/main.bbl"; rm -rf "$BIB"

# 3. package
tar -czf "$OUT" -C "$STAGE" .
echo "package: $OUT ($(du -h "$OUT" | cut -f1))"
rm -f "$ZIP"; (cd "$STAGE" && zip -q -r -X "$ZIP" .)
echo "zip (same files): $ZIP ($(du -h "$ZIP" | cut -f1))"
tar -tzf "$OUT" | sort | sed 's/^/  /'

# 4. test-compile the extracted package in a clean directory (no bibtex, as on arXiv)
tar -xzf "$OUT" -C "$TEST"
for i in 1 2 3; do run_tex "$TEST" pdflatex -interaction=nonstopmode -halt-on-error main.tex >/dev/null; done
LOG="$TEST/main.log"
if grep -qE "^! |undefined references|Citation .* undefined|Reference .* undefined" "$LOG"; then
  echo "build_arxiv: errors or undefined references in the test compile:" >&2
  grep -E "^! |undefined" "$LOG" | sort -u >&2; exit 1
fi
PAGES=$(pdfinfo "$TEST/main.pdf" | awk '/^Pages:/{print $2}')
REF=$(pdfinfo paper/main.pdf | awk '/^Pages:/{print $2}')
echo "test compile ($ENGINE pdflatex): $PAGES pages; paper/main.pdf: $REF pages"
[ "$PAGES" = "$REF" ] && echo "page count matches" || { echo "page count differs" >&2; exit 1; }
