root=/share/home/lcry/bq/1-metad/2-drug/ok/1-ala/2-fen

#bash submit.sh "$root/2-29-32" -- \
#bash submit.sh "$root"/[0-9]*-*/ -- \
#    --tag lipid_fef \
#    --start-ns 30 \
#    --bandwidth 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.12 0.15 0.20 0.30 \
#    --bins 15 15 15 \
#    --min-count 3 \
#    --min-ess 2 \
#    --delta-g 1.0 \
#    --degrees

#bash run.sh analyze "$root"/[0-9]*-*/ \
#bash run.sh analyze "$root/6-27.5-29" \
#    --from-tag lipid_fef \
#    --tag lipid_fef2 \
#    --bandwidth 0.03 0.04 0.05 0.06 0.07 0.08 0.09 0.10 0.12 0.15 0.20 0.30 \
#    --bins 15 15 15 \
#    --min-count 3 \
#    --min-ess 2 \
#    --delta-g 0.5 \
#    --degrees
bash run.sh stitch "$root" \
    --tag lipid_fef \
    --far-z -40 \
    --out "$root/stitched_fef2"
