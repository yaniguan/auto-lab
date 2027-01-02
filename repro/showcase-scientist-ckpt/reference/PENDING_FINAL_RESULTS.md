# Final Reference Results

The H100 SXM 80GB Qwen3-4B showcase run finished. The instance was terminated after the final results were pulled and checksum-verified. Cumulative spend recorded for the showcase instances is $77.08.

The full run trained recovery and design. Protocol was not included: its pilot SFT strict score rose from 0% to 10%, below the +15 point gate.

The selected export is grpo_s1, chosen on dev strict accuracy. GRPO is kept only if its dev strict score is at least the SFT score.

## Strict accuracy

Base Qwen3-4B was evaluated on dev only (n=100). Trained arms use dev n=500, test_id n=1000, and test_ood n=1000.

| Arm | Recovery dev / test_id / test_ood | Design dev / test_id / test_ood |
|---|---|---|
| Base, 3-shot (dev only) | 0.000 / - / - | 0.030 / - / - |
| SFT | 0.386 / 0.339 / 0.160 | 0.646 / 0.606 / 0.252 |
| GRPO s0 | 0.524 / 0.500 / 0.237 | 0.650 / 0.635 / 0.258 |
| GRPO s1 | 0.542 / 0.489 / 0.237 | 0.662 / 0.629 / 0.269 |
| GRPO format-only s0 (aborted) | 0.374 / 0.332 / 0.159 | 0.618 / 0.574 / 0.274 |

The format-only control aborted after 20 of 100 planned steps because the zero-variance fraction stayed above 0.3 for 20 consecutive steps.

Files:

- final/RESULTS.md: strict accuracy, parse rate, leakage, closed loop, and profiling
- final/metrics.csv
- final/eval/: per-arm evaluation summaries, including strict 95% intervals
- final/final_selection.json
- final/analysis.md: what holds up, caveats, and claims that are not supported
- final/profile_summary.md and final/profiling_steps.csv
- final/strict_accuracy.png and final/step_time_breakdown.png
- final/adapter_sha256.txt: checksums of the selected grpo_s1 export

## Final adapter

The selected adapter is showcase_grpo_s1_adapter.tar.gz on GitHub Release repro-gpu-v1.

    python3 repro/common/fetch_release_asset.py showcase_grpo_s1_adapter.tar.gz --dest /tmp/showcase-adapter --extract /tmp/showcase-adapter
    (cd /tmp/showcase-adapter && sha256sum -c "$OLDPWD/repro/showcase-scientist-ckpt/reference/final/adapter_sha256.txt")

Archive sha256: fb67f7bbaa4a8836b6c112f9f41412af2dfb4f4798b74f0764ebfa8855230176 (491464700 bytes).
adapter_model.safetensors sha256: b7a33a27d1943e74b0087e5969d1fb52752ccabbdd954eea8f7b33cc2ccd3a4d.

## Profiling code used for the short rerun

The vendored training code matches labbench-posttrain@4c614ef except for the profiling fix applied after the first torch-profiler pass failed while saving a trace:

- code/src/labpt/profiling.py sets profile_memory=False and with_stack=False.
- code/scripts/showcase/full_run.py drops --nvtx from the SFT torch-profiler command.
- code/scripts/showcase/profile_recovery.py is the short profiler wrapper used for the recovery rerun.

## Limitations

- Base-model scores are dev only.
- GRPO improves recovery on both seeds and all three splits. The design gain over SFT is small, and the aborted format-only control scored 0.274 on design test_ood, above both GRPO seeds.
- The trained model remains below the scripted teachers.
- Out-of-distribution strict accuracy is much lower than in-distribution accuracy.
- The closed-loop demo accepted 0 of 5 trained rounds because the protocol step failed in every scenario.
- These are simulated tasks with programmatic rewards. They are not wet-lab or drug-discovery results, and they do not support a multiplicative improvement claim.
- The Nsight GRPO capture used the Hugging Face rollout engine, so its rollout share does not describe the vLLM training runs.
