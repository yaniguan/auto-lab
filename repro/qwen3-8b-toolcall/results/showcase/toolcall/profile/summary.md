# Profile summary

| Run | Stage | Steps | step s (mean) | tokens/s (mean) | peak GPU GB | rollout | score | fwd_bwd | opt |
|---|---|---|---|---|---|---|---|---|---|
| runs/showcase/toolcall/profile_grpo | grpo | 4 | None | 1091.4 | 53.921 | - | - | - | - |
| runs/showcase/toolcall/profile_grpo_torch | grpo | 4 | None | 1093.5 | 53.921 | - | - | - | - |
| runs/showcase/toolcall/profile_sft | sft | 6 | None | 3200.2 | 25.542 | - | - | - | - |
| runs/showcase/toolcall/profile_sft_torch | sft | 6 | None | 2981.8 | 25.542 | - | - | - | - |
| runs/showcase/toolcall/sft | sft | 300 | None | 4494.1 | 26.225 | - | - | - | - |

GPU sampling: utilization.gpu [%]: mean 42.6, p95 100.0, utilization.memory [%]: mean 24.4, p95 62.0, memory.used [MiB]: mean 35638.4, p95 69919.0, power.draw [W]: mean 346.4, p95 667.0, temperature.gpu: mean 43.8, p95 59.0

Nsight `nsys_grpo`: timeline `results/showcase/toolcall/profile/nsys_grpo/showcase.nsys-rep` (present)
- :fwd_bwd: 93.94 s over 4 ranges
- :rollout: 35.60 s over 12 ranges
- :score: 3.09 s over 768 ranges
- CCCL:cub::DeviceSelect::Flagged: 0.02 s over 512 ranges
- CCCL:cub::DeviceReduce::Sum: 0.01 s over 512 ranges
- cuBLAS:cublasCreate_v2: 0.01 s over 1 ranges
- CCCL:cub::DeviceScan::InclusiveScan: 0.00 s over 157 ranges
- CCCL:cub::DeviceScan::InclusiveSumByKey: 0.00 s over 34 ranges

Nsight `nsys_sft`: timeline `results/showcase/toolcall/profile/nsys_sft/showcase.nsys-rep` (present)
- :fwd: 22.38 s over 96 ranges
- :aten::copy_, seq = 433632, op_id = 5598219: 0.73 s over 1 ranges
- :aten::copy_, seq = 433632, op_id = 5591905: 0.73 s over 1 ranges
- :LigerRMSNormFunction, seq = 0, op_id = 15958: 0.53 s over 1 ranges
- :aten::linear, seq = 360278, op_id = 4600266: 0.22 s over 1 ranges
- :aten::matmul, seq = 360278, op_id = 4600270: 0.22 s over 1 ranges
- :aten::mm, seq = 360279, op_id = 4600273: 0.22 s over 1 ranges
- :aten::linear, seq = 106400, op_id = 1358038: 0.22 s over 1 ranges
- :aten::matmul, seq = 106401, op_id = 1358042: 0.22 s over 1 ranges
- :aten::mm, seq = 106402, op_id = 1358045: 0.22 s over 1 ranges
- torch profiler `torch_grpo`: `results/showcase/toolcall/profile/torch_grpo/trace.json` (chrome://tracing or Perfetto)
- torch profiler `torch_sft`: `results/showcase/toolcall/profile/torch_sft/trace.json` (chrome://tracing or Perfetto)
