#!/bin/bash
#SBATCH -J hg38-p31b
#SBATCH -p normal
#SBATCH -c 2
#SBATCH --mem=8G
#SBATCH -t 00:25:00
#SBATCH -o prep-%j.log
set -euo pipefail
source ../../env/paths.sh
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
dir="$ACESO_EXTERNAL/genome/hg38"
mkdir -p "$dir"
cd "$L_SCRATCH_JOB"
df -h .
curl -fLsS --retry 3 --max-time 900 https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz -o hg38.fa.gz
echo '1c9dcaddfa41027f17cd8f7a82c7293b  hg38.fa.gz' | md5sum -c -
gzip -dc hg38.fa.gz > hg38.fa
"$ACESO_ENV/bin/python" -c 'import pysam; pysam.faidx("hg38.fa"); fa=pysam.FastaFile("hg38.fa"); print(len(fa.references)); assert [fa.get_reference_length(c) for c in ["chr1","chr22","chrX","chrY","chrM"]]==[248956422,50818468,156040895,57227415,16569]'
cp -n hg38.fa hg38.fa.fai "$dir/"
cd "$SLURM_SUBMIT_DIR"
"$ACESO_ENV/bin/python" -u prepare.py
