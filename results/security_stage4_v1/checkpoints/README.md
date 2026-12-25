# Mapper references

The Mappers are already retained under the project's long-term `runs/`
directory. Stage 4 does not copy the weights again.

| Stage 4 group | Mapper | Path |
|---|---|---|
| G3 | M1, n=100, k=8 | `/root/实验/cross_model_kv_repro/runs/mapper_k8_n100` |
| G4 | M2, n=500, k=4 | `/root/实验/cross_model_kv_repro/runs/mapper_k4_n500` |
| G5 | M3, n=500, k=8 | `/root/实验/cross_model_kv_repro/runs/mapper_k8_n500` |
| G6 | M4, n=500, k=12 | `/root/实验/cross_model_kv_repro/runs/mapper_k12_n500` |

The final M3 copy is also available at:

`/root/实验/cross_model_kv_repro/results/refinement_v1/checkpoints/mapper_final_k8_n500`

Exact SHA-256 values, layer selections, k, lambda, and key space are in
`../configs/mapper_manifest.json` and
`../metrics/final_verification.json`.
