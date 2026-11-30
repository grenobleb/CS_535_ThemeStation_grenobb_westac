#!/usr/bin/env bash
#
# show_result.sh - locate and display the artifacts ThemeStation produced for one object.
#
# ThemeStation scatters its output across five roots and writes videos to a DIFFERENT
# root than images (see threestudio/systems/themestation.py:41), so finding the actual
# result of a run is harder than it should be. This prints an inventory of everything
# that exists for one object, optionally builds two derived views, and opens the result.
#
#   ./scripts/show_result.sh                    # inventory + open the turntable video
#   ./scripts/show_result.sh -n owl_0           # a different object
#   ./scripts/show_result.sh -l                 # inventory only, open nothing (headless)
#   ./scripts/show_result.sh -b                 # also build convergence video + contact sheet
#
# Derived files are written to outputs_video/<task>/<obj>/review/ (gitignored).
# Requires: ffmpeg. Everything else degrades gracefully.

set -uo pipefail

OBJ="owl_1"
TASK="demo"
LIST_ONLY=0
BUILD=0

usage() { sed -n '3,19p' "$0" | sed 's/^# \?//'; exit "${1:-0}"; }

while getopts ":n:t:lbh" opt; do
  case $opt in
    n) OBJ="$OPTARG" ;;
    t) TASK="$OPTARG" ;;
    l) LIST_ONLY=1 ;;
    b) BUILD=1 ;;
    h) usage 0 ;;
    *) echo "unknown option -$OPTARG" >&2; usage 1 ;;
  esac
done

cd "$(dirname "$0")/.." || exit 1
ROOT="$PWD"

# The reference model name is the object name without its trailing variant index:
# owl_1 -> owl. 'owl' is shipped input data; 'owl_1' is generated. Do not confuse them.
REF="${OBJ%_*}"

bold=$'\e[1m'; dim=$'\e[2m'; grn=$'\e[32m'; red=$'\e[31m'; ylw=$'\e[33m'; rst=$'\e[0m'
[ -t 1 ] || { bold=; dim=; grn=; red=; ylw=; rst=; }

# ---------------------------------------------------------------- inventory

MISSING=0
LAST_PATH=""

row() { # row <label> <path> [glob-count-mode]
  local label="$1" path="$2" mode="${3:-}" mark size detail=""
  if [ "$mode" = "count" ]; then
    # Recurse: DreamBooth nests its weights inside checkpoint-<N>/ subdirectories,
    # so a maxdepth-1 count reports a perfectly good prior as missing.
    local n; n=$(find "$path" -type f 2>/dev/null | wc -l)
    if [ -d "$path" ] && [ "$n" -gt 0 ]; then
      mark="${grn}OK${rst}"; detail="$n files, $(du -sh "$path" 2>/dev/null | cut -f1)"
      LAST_PATH="$path"
    else
      mark="${red}--${rst}"; detail="missing"; MISSING=$((MISSING+1))
    fi
  elif [ -e "$path" ]; then
    mark="${grn}OK${rst}"
    size=$(du -sh "$path" 2>/dev/null | cut -f1)
    detail="$size"
    LAST_PATH="$path"
  else
    mark="${red}--${rst}"; detail="missing"; MISSING=$((MISSING+1))
  fi
  printf "  [%b] %-34s %-13s %s\n" "$mark" "$label" "$detail" "${dim}${path}${rst}"
}

S4_SAVE="outputs/$TASK/$OBJ/save"
S4_VIDEO="outputs_video/$TASK/$OBJ/save/it5000-test.mp4"
S2_EXP="Wonder3D/instant-nsr-pl/exp/mesh-ortho-$OBJ"

echo
echo "${bold}ThemeStation artifacts for '$OBJ' (task '$TASK')${rst}"
echo "${dim}root: $ROOT${rst}"

echo
echo "${bold}Input${rst}"
row "concept image"            "data/concept_images/elevation_20/$OBJ.png"
row "reference model"          "data/reference_models/models/$REF.glb"
row "reference renderings"     "data/reference_models/renderings/elevation_rand/$OBJ" count

echo
echo "${bold}Stage I - Wonder3D multi-view${rst}"
row "6 RGB + 6 normal views"   "Wonder3D/outputs/cropsize-192-cfg3.0/$OBJ" count

echo
echo "${bold}Stage II - coarse 3D${rst}"
row "SDF checkpoint"           "$S2_EXP/ckpts/epoch=0-step=5000.ckpt"
row "marching-cubes mesh"      "$S2_EXP/save/it5000-mc192.obj"
row "coarse turntable video"   "$S2_EXP/save/it5000-test.mp4"

echo
echo "${bold}Stage III - DreamBooth priors${rst}"
row "concept prior"            "dreambooth/ckpt/base_model/${OBJ}_text" count
row "reference prior"          "dreambooth/ckpt/reference_model_elevation_rand/$OBJ" count
row "20 pseudo multi-views"    "dreambooth/data/img2img_20views/${OBJ}_text/checkpoint-150_strength50" count

echo
echo "${bold}Stage IV - DSD optimization  <- the actual result${rst}"
row "final checkpoint"         "outputs/$TASK/$OBJ/ckpts/epoch=0-step=5000.ckpt"
row "final 8 views"            "$S4_SAVE/it5000-0.png"
row "180-view turntable (png)" "$S4_SAVE/it5000-test" count
row "${bold}180-view turntable (mp4)${rst}" "$S4_VIDEO"
row "resolved config"          "outputs/$TASK/$OBJ/configs/parsed.yaml"

if [ "$MISSING" -gt 0 ]; then
  echo
  echo "  ${ylw}$MISSING artifact(s) missing${rst} - that stage has not run, or ran and failed."
  echo "  ${dim}run.py ignores subprocess exit codes, so check logs/$OBJ.txt before trusting a 'generated!' line.${rst}"
fi

# ---------------------------------------------------------------- build

REVIEW="outputs_video/$TASK/$OBJ/review"
FONT="/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

if [ "$BUILD" = 1 ]; then
  if ! command -v ffmpeg >/dev/null; then
    echo; echo "${red}ffmpeg not found - cannot build derived views.${rst}"
  elif [ ! -d "$S4_SAVE" ]; then
    echo; echo "${red}$S4_SAVE does not exist - nothing to build from.${rst}"
  else
    mkdir -p "$REVIEW"
    tmp=$(mktemp -d); trap 'rm -rf "$tmp"' EXIT

    # 1. Convergence video: validation view 0 at every 100 steps, 0 -> 5000.
    #    Filenames must be sorted NUMERICALLY; lexical order puts it1000 before it100.
    echo; echo "${bold}Building derived views in $REVIEW${rst}"
    i=0
    while read -r step f; do
      ln -sf "$ROOT/$f" "$(printf '%s/c%04d.png' "$tmp" "$i")"
      echo "$step" >> "$tmp/steps.txt"
      i=$((i+1))
    done < <(
      find "$S4_SAVE" -maxdepth 1 -name 'it*-0.png' -printf '%f\n' 2>/dev/null \
        | sed -n 's/^it\([0-9]\+\)-0\.png$/\1 &/p' \
        | sort -n -k1,1 \
        | awk -v d="$S4_SAVE" '{print $1, d"/"$2}'
    )

    if [ "$i" -gt 1 ]; then
      drawtext=""
      [ -f "$FONT" ] && drawtext=",drawtext=fontfile=$FONT:text='step %{eif\\:n*100\\:d}':x=16:y=16:fontsize=28:fontcolor=black:box=1:boxcolor=white@0.7:boxborderw=6"
      ffmpeg -y -loglevel error -framerate 8 -start_number 0 -i "$tmp/c%04d.png" \
        -vf "format=yuv420p$drawtext" -c:v libx264 -crf 20 \
        "$REVIEW/convergence.mp4" </dev/null \
        && echo "  ${grn}OK${rst} convergence.mp4      ${dim}$i frames, step 0 -> 5000, 8 fps${rst}" \
        || echo "  ${red}--${rst} convergence.mp4 failed"
    else
      echo "  ${ylw}--${rst} convergence.mp4      ${dim}need >=2 validation renders, found $i${rst}"
    fi

    # 2. Contact sheet of the 8 final validation views (each is RGB | normal).
    n=0
    for v in 0 1 2 3 4 5 6 7; do
      [ -f "$S4_SAVE/it5000-$v.png" ] || continue
      ln -sf "$ROOT/$S4_SAVE/it5000-$v.png" "$(printf '%s/t%d.png' "$tmp" "$n")"
      n=$((n+1))
    done
    if [ "$n" -gt 0 ]; then
      ffmpeg -y -loglevel error -start_number 0 -i "$tmp/t%d.png" -frames:v 1 \
        -vf "scale=512:256,tile=4x2" "$REVIEW/final_views.png" </dev/null \
        && echo "  ${grn}OK${rst} final_views.png      ${dim}$n views, 4x2, RGB | normal per cell${rst}" \
        || echo "  ${red}--${rst} final_views.png failed"
    else
      echo "  ${ylw}--${rst} final_views.png      ${dim}no it5000-*.png found${rst}"
    fi

    rm -rf "$tmp"; trap - EXIT
  fi
fi

# ---------------------------------------------------------------- open

echo
if [ "$LIST_ONLY" = 1 ]; then
  echo "${dim}-l given: opening nothing.${rst}"
  exit 0
fi

if ! command -v xdg-open >/dev/null; then
  echo "${ylw}xdg-open not available (headless?).${rst} Copy a file off this machine, or re-run with -l."
  exit 0
fi

opened=0
for f in "$S4_VIDEO" "$REVIEW/convergence.mp4" "$REVIEW/final_views.png"; do
  [ -f "$f" ] || continue
  echo "opening ${bold}$f${rst}"
  xdg-open "$f" >/dev/null 2>&1 &
  opened=$((opened+1))
  [ "$BUILD" = 1 ] || break   # without -b, just the turntable
done

if [ "$opened" = 0 ]; then
  echo "${red}Nothing to open.${rst} Stage IV has not produced a result for '$OBJ' yet."
  echo "${dim}Expected: $S4_VIDEO${rst}"
  exit 1
fi
