#!/bin/bash
set -euo pipefail
test ! -e frozen.sha256
sha256sum -c cohort.sha256
test "$(wc -l <variants.tsv)" -eq 837
cat cohort.sha256 >frozen.sha256
sha256sum protocol.md prepare.py gpu.sh score.py analysis.sh B.py C.py D.py ../pilot17/kernels.py ../../../../epione/models/aceso/{_alphagenome,_v2_decoder,_predict,_decoder}.py ../../../../epione/models/scooby/_dataset.py >>frozen.sha256
sha256sum -c frozen.sha256
date -Iseconds >freeze.txt
sha256sum frozen.sha256 >>freeze.txt
cat freeze.txt
