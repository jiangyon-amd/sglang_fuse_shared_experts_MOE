# MXFP4 + MTP (EAGLE/NEXTN: steps3 topk1 draft4) — random 1k/1k, ctx16384 maxreq64
# FSE+MTP (patched, fusion on) vs AMD base+MTP (clean, no fusion). Output token throughput (tok/s)
# accept length: base ~3.2-3.4, FSE ~2.7-3.1 (patch skips FSE MTP-draft bf16 shared_expert -> lower accept)

## TP=4    base+MTP   FSE+MTP    | non-MTP(FSE)  MTP-speedup(FSE)
conc1      208.54     203.47     |  -            -
conc4      673.45     663.70     |  380.68       +74%
conc16     1826.37    1735.14    |  -            -
conc32     2790.82    2658.12    |  -            -
conc64     3921.35    3642.94    |  3083.50      +18%

## TP=2    base+MTP   FSE+MTP    | non-MTP(FSE)  MTP-speedup(FSE)
conc1      132.53     57.97 (!)  |  -            anomaly (reproducible)
conc4      564.45     525.85     |  300.02       +75%
conc16     1407.10    1275.63    |  -            -
conc32     2014.51    1845.04    |  -            -
conc64     2749.71    2461.76    |  2153.21      +14%

# Finding: under MTP, base >= FSE (by ~3-7%) because patch over-skips the MTP draft layer
# bf16 shared_expert (no mxfp4 replacement there) -> accept drops ~3.3 -> ~2.9.
# Fix: skip condition should exclude mtp.* layers (only main layers have mxfp4 shared shard).
