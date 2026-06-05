# Results — MXFP4 shared-expert + MoE fusion (FSE)

Model: Qwen3.5-397B-A17B-MXFP4 · sglang v0.5.12 + aiter · MI350X (gfx950) · TP=4
Config: strict (ctx131072, max-running256, mem0.9, disable-radix, attn=aiter) + `--enable-aiter-allreduce-fusion`.
Bench: `sglang.bench_serving`, random ISL=1000/OSL=1000.

## Correctness — full gsm8k (1319, 5-shot, temp=0)
| model | flexible | strict |
|---|---|---|
| AMD base (bf16 attn, mxfp4 MoE, bf16 shared, no FSE) | 0.9727 | 0.9719 |
| **Ours (bf16 attn, mxfp4 MoE, mxfp4 shared FUSED)** | **0.9727** | **0.9719** |
| w4a4-sa variant (w4a4 attn) | 0.9712 | 0.9704 |

→ FSE is **lossless** (identical to AMD base). bf16-attn variant is the best-accuracy mxfp4 config.

## Performance — our FSE vs AMD base (back-to-back, same conditions)
| conc | AMD base (tok/s) | our FSE (tok/s) | Δ throughput | ΔTPOT |
|---|---|---|---|---|
| 4   | 384.0  | 435.8  | +13.5% | −11.5% |
| 8   | 726.4  | 802.8  | +10.5% | −9.7%  |
| 16  | 1280.5 | 1428.5 | +11.6% | −9.8%  |
| 32  | 2098.2 | 2213.4 | +5.5%  | −5.4%  |
| 64  | 3331.3 | 3419.1 | +2.6%  | −2.8%  |
| 128 | 5033.8 | 5096.9 | +1.3%  | −1.4%  |
| 256 | 6555.3 | 6730.9 | +2.7%  | −2.4%  |

Net: **+2.6~13.5% throughput, lossless.** Largest at low/mid concurrency (comm fraction higher).

## Pure FSE effect (mxfp4 shared FUSED vs mxfp4 shared SEPARATE, back-to-back, +ARF)
| conc | separate | fused | Δ |
|---|---|---|---|
| 64  | 3249.8 | 3419.1 | +5.2% |
| 128 | 4916.7 | 5126.5 | +4.3% |
| 256 | 6475.3 | 6723.8 | +3.8% |

## Why mxfp4 FSE benefit < FP8 FSE (+8~11%)
FSE's main saving = folding the standalone shared-expert dense GEMM into the MoE; that GEMM scales with
weight bytes, and the mxfp4 shared expert (4-bit) is ~half of fp8's (8-bit), so folding saves ~half.
comm (all-reduce) is a bandwidth wall (~3% of decode at high conc), so the comm-saving part is small.
Not an implementation flaw — a consequence of mxfp4 already being lean.

shared-expert form (c64, strict+ARF): bf16 separate 3310 → mxfp4 separate 3220 (−2.7%, a4w4 dense slow at small M)
→ mxfp4 FUSED 3391 (+5.3% over separate). mxfp4 shared is only worth it WHEN fused.
