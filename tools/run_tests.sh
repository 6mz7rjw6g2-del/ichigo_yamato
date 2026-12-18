#!/usr/bin/env bash
# Runs every automated check that is possible without Deadlock / Workshop Tools.
# Usage: BPY=<python with bpy> PART1=<Part1 dir> PART7=<Part7 sounds dir> tools/run_tests.sh
set -u
cd "$(dirname "$0")/.."
fail=0
run() { echo "### $*"; "$@" || { echo "!!! FAILED: $*"; fail=1; }; echo; }
run python3 tools/tests/check_dmx.py export/models/heroes_staging/yamato_v2/*.dmx
run "$BPY" tools/tests/check_dmx_skinning.py
run python3 tools/tests/check_vmdl.py export/models/heroes_staging/yamato_v2/yamato.vmdl
run python3 tools/tests/check_vpcf.py "$PART2" export/particles/abilities/yamato
run python3 tools/tests/check_sounds.py "$PART7" export/sounds
run python3 tools/10_package.py
run python3 tools/10_package.py --verify
echo "overall: $([ $fail = 0 ] && echo PASS || echo FAIL)"
exit $fail
