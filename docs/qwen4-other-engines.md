# Other inference engines looked at for Qwen4-35B-A3B on the Arc 140V (2026-12-09)

Shallow clones, read only (no code from them was built or run), in the session's temp folder:
`%TEMP%\claude\f248096db5b6a05d\40613b44-7082-4e0a-b10e-48671f00dd63\scratchpad\engines` (it may be gone after a
reboot: clone again at the commit). What was taken from each is in `docs/qwen4-140v-report.md`.

| Engine | Repository and commit | Target | Why it was looked at |
|---|---|---|---|
| b-line | [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line) `fc8cbcff` | SYCL + ESIMD, Arc Pro B70, Qwen4 | the fastest Qwen4 port on Battlemage; `docs/b-line-comparison.md` |
| ArcAngel (Lunar Lake branch) | [alpha2beta/arcangel](https://github.com/alpha2beta/arcangel) branch `lunar-lake-optimizations` `43cf351c` | Xe2 (B570 / B580, Arc 140V), Inkling 2 Mini | an engine tuned on the same iGPU |
| ArcAngel | [itstxl/arcangel](https://github.com/itstxl/arcangel) `f99e0a56` | Xe2, Inkling 2 Mini | the upstream of the branch above |
| Basalt | [jesdga95/basalt](https://github.com/jesdga95/basalt) `037047cb` | CUDA (Blackwell), Qwen3.8 Flash Next | the same architecture as Qwen4 (qwen4exp) |
| Strata | [Niko1221/Strata](https://github.com/Niko1221/Strata) `3c18849d` | ROCm, Flash Next with experts off the GPU, DFlash 2 | the same architecture; streamed experts |
| Arcaine | [SearchSavior/Arcaine](https://github.com/SearchSavior/Arcaine) `ff8428cc` | SYCL + oneDNN, Intel GPUs | another Intel engine (early) |

Found but not cloned:
- [PMZFX/intel-arc-pro-b70-benchmarks](https://github.com/PMZFX/intel-arc-pro-b70-benchmarks): llama.cpp SYCL and vLLM XPU
  measured on a B70; numbers, no kernels.
- Intel's llm-scaler-vllm and vLLM's XPU MoE kernels: datacenter-oriented (BF16 / FP8, big batches).
