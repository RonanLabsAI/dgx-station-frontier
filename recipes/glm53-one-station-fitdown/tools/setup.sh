#!/usr/bin/env bash
# Copyright 2026 RonanLabs. SPDX-License-Identifier: Apache-2.0
# Fetch the two upstream pieces this recipe uses, at the commits the preregistered runs used, and check every file
# against the sha256 recorded in the study's freeze manifest.
#   - J-M Recipes (MIT) @ 185c8f5: the baseline's patches and the 7,360-slot map (also copied into rb/configs/).
#   - b12x (Local Inference Lab) master @ 2cc7f66a: imported by the sidecar at start-up; computes nothing on this path.
set -euo pipefail
HERE=$(cd "$(dirname "$0")/.." && pwd); V=$HERE/vendor; mkdir -p "$V" "$HERE/rb/configs"
clone() {  # clone <url> <dir> <commit>
  [ -d "$2/.git" ] || git clone -q "$1" "$2"
  git -C "$2" fetch -q origin && git -C "$2" checkout -q "$3"
}
clone https://github.com/J-M-Recipes/recipes "$V/jm-recipes" 185c8f5
clone https://github.com/local-inference-lab/b12x "$V/b12x" 2cc7f66a
ln -sfn "$V/jm-recipes/recipes/dgx-station-gb300/glm-5.3-nvfp4-uva-slot-cache" "$V/jm-recipe"
cp "$V/jm-recipe/configs/slots-7360-ctx256k.json" "$HERE/rb/configs/"
(cd "$HERE/rb" && sha256sum -c --quiet SHA256SUMS) && echo "rb/: all files match the freeze manifest"
(cd "$V/jm-recipe" && sha256sum -c --quiet "$HERE/tools/jm-recipe.sha256") && echo "J-M recipe: baseline files match"
echo "ae65b4070cd21dd06d47487d8722916203cc98f8634cf662c6fe92c953120f0c  $HERE/rb/configs/slots-7360-ctx256k.json" | sha256sum -c --quiet \
  && echo "slot map: matches"
