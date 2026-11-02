
## gdn_kernel
| date | host | gpu | gpu_cc | import_fla | import_causal_conv1d | forward | fallback_to_reference | fused_gdn |
|---|---|---|---|---|---|---|---|---|
| 2026-10-13T12:04:17 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | 7.5 | ok | ModuleNotFoundError: No module named 'causal_conv1d' | ok | ['causal_conv1d_fn', 'causal_conv1d_update'] | False |

## decode
| date | host | gpu | model | quant | context | method | chunk | n_decode | weights_vram_gib | ttft_ms | peak_vram_prefill_gib | peak_vram_decode_gib | ms_per_token | transfer_ms | kv_append_ms | cpu_attn_ms | oom | error |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-10-13T12:06:36 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | None | 32768 | b1 | 2048 | 32 | 3.505 | 119814.9 | 5.809 | 4.885 | 36.97 |  |  |  |  |  |
| 2026-10-13T12:06:55 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | None | 65536 | b1 | 2048 | 32 | 3.505 | 17358.8 | 6.184 | 5.292 | 54.75 |  |  |  |  |  |
| 2026-10-13T12:07:47 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | None | 131072 | b1 | 2048 | 32 | 3.505 | 48215.9 | 7.793 | 6.105 | 96.12 |  |  |  |  |  |
| 2026-10-13T12:08:16 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | None | 32768 | b2 | 2048 | 32 | 3.505 | 9242.9 | 5.809 | 4.542 | 87.35 | 51.42 | 0.33 |  |  |  |
| 2026-10-13T12:08:40 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | None | 65536 | b2 | 2048 | 32 | 3.505 | 17527.5 | 6.184 | 4.604 | 155.02 | 102.54 | 0.34 |  |  |  |
| 2026-10-13T12:09:40 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | None | 131072 | b2 | 2048 | 32 | 3.505 | 48616.5 | 7.793 | 4.73 | 295.68 | 205.12 | 0.35 |  |  |  |
| 2026-10-13T12:10:11 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | None | 32768 | b3 | 2048 | 32 | 3.505 | 9243.7 | 5.809 | 4.48 | 81.38 |  | 0.68 | 32.5 |  |  |
| 2026-10-13T12:10:35 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | None | 65536 | b3 | 2048 | 32 | 3.505 | 17551.6 | 6.184 | 4.48 | 118.4 |  | 0.71 | 66.77 |  |  |
| 2026-10-13T12:11:35 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | None | 131072 | b3 | 2048 | 32 | 3.505 | 48649.1 | 7.793 | 4.481 | 178.28 |  | 0.7 | 127.75 |  |  |
| 2026-10-13T12:15:05 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-9B | nf4 | 8192 | b1 | 2048 | 32 | 7.418 | 25539.8 | 9.634 | 8.687 | 62.7 |  |  |  |  |  |
| 2026-10-13T12:15:13 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-9B | nf4 | 32768 | b1 | 2048 | 32 | 7.418 |  |  |  |  |  |  |  | True | CUDA out of memory. Tried to allocate 970.00 MiB. GPU 0 has a total capacity of 10.57 GiB of which 106.00 MiB is free. Including non-PyTorch memory, this process has 10.46 GiB memory in use. Of the al |
| 2026-10-13T12:15:21 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-9B | nf4 | 65536 | b1 | 2048 | 32 | 7.418 |  |  |  |  |  |  |  | True | CUDA out of memory. Tried to allocate 970.00 MiB. GPU 0 has a total capacity of 10.57 GiB of which 106.00 MiB is free. Including non-PyTorch memory, this process has 10.46 GiB memory in use. Of the al |
| 2026-10-13T12:15:52 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-9B | nf4 | 65536 | b2 | 2048 | 32 | 7.418 |  |  |  |  |  |  |  | True | CUDA out of memory. Tried to allocate 970.00 MiB. GPU 0 has a total capacity of 10.57 GiB of which 480.00 MiB is free. Including non-PyTorch memory, this process has 10.10 GiB memory in use. Of the al |
| 2026-10-13T12:15:59 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-9B | nf4 | 131072 | b2 | 2048 | 32 | 7.418 |  |  |  |  |  |  |  | True | CUDA out of memory. Tried to allocate 970.00 MiB. GPU 0 has a total capacity of 10.57 GiB of which 306.00 MiB is free. Including non-PyTorch memory, this process has 10.27 GiB memory in use. Of the al |

## ruler
| date | host | gpu | model | method | task | context | n | score |
|---|---|---|---|---|---|---|---|---|
| 2026-10-13T12:18:10 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3-1.7B | dense | niah_multikey | 8192 | 25 | 100.0 |
| 2026-10-13T12:19:01 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3-1.7B | dense | vt | 8192 | 25 | 64.8 |
| 2026-10-13T12:19:36 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3-1.7B | dense | qa | 8192 | 25 | 80.0 |
| 2026-10-13T12:21:05 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3-1.7B | dense | niah_multikey | 16384 | 25 | 100.0 |
| 2026-10-13T12:22:52 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3-1.7B | dense | vt | 16384 | 25 | 60.0 |
| 2026-10-13T12:24:26 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3-1.7B | dense | qa | 16384 | 25 | 80.0 |
| 2026-10-13T12:28:35 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3-1.7B | dense | niah_multikey | 32768 | 25 | 100.0 |
| 2026-10-13T12:33:11 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3-1.7B | dense | vt | 32768 | 25 | 57.6 |
| 2026-10-13T12:37:35 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3-1.7B | dense | qa | 32768 | 25 | 48.0 |
| 2026-10-13T12:39:37 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | dense | niah_multikey | 8192 | 25 | 100.0 |
| 2026-10-13T12:40:41 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | dense | vt | 8192 | 25 | 34.4 |
| 2026-10-13T12:41:28 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | dense | qa | 8192 | 25 | 84.0 |
| 2026-10-13T12:43:13 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | dense | niah_multikey | 16384 | 25 | 100.0 |
| 2026-10-13T12:44:57 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | dense | vt | 16384 | 25 | 50.4 |
| 2026-10-13T12:46:27 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | dense | qa | 16384 | 25 | 80.0 |
| 2026-10-13T12:49:54 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | dense | niah_multikey | 32768 | 25 | 96.0 |
| 2026-10-13T12:53:19 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | dense | vt | 32768 | 25 | 78.4 |
| 2026-10-13T12:56:29 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | dense | qa | 32768 | 25 | 72.0 |

## kmeans_coverage
| date | host | gpu | model | context | layer | cluster_size | budget | cluster_cov | oracle_cov | keys_used_pct |
|---|---|---|---|---|---|---|---|---|---|---|
| 2026-10-13T12:57:02 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 3 | 16 | 0.01 | 48.3 | 64.3 | 1.03 |
| 2026-10-13T12:57:04 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 3 | 16 | 0.05 | 71.9 | 84.2 | 5.03 |
| 2026-10-13T12:57:04 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 3 | 32 | 0.01 | 46.0 | 64.3 | 1.07 |
| 2026-10-13T12:57:04 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 3 | 32 | 0.05 | 69.6 | 84.2 | 5.06 |
| 2026-10-13T12:57:04 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 3 | 64 | 0.01 | 44.0 | 64.3 | 1.13 |
| 2026-10-13T12:57:04 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 3 | 64 | 0.05 | 67.2 | 84.2 | 5.12 |
| 2026-10-13T12:57:04 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 7 | 16 | 0.01 | 48.0 | 70.6 | 1.03 |
| 2026-10-13T12:57:04 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 7 | 16 | 0.05 | 69.8 | 87.5 | 5.03 |
| 2026-10-13T12:57:05 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 7 | 32 | 0.01 | 43.3 | 70.6 | 1.07 |
| 2026-10-13T12:57:05 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 7 | 32 | 0.05 | 66.1 | 87.5 | 5.06 |
| 2026-10-13T12:57:05 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 7 | 64 | 0.01 | 38.4 | 70.6 | 1.12 |
| 2026-10-13T12:57:05 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 7 | 64 | 0.05 | 61.3 | 87.5 | 5.13 |
| 2026-10-13T12:57:05 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 11 | 16 | 0.01 | 40.5 | 63.6 | 1.03 |
| 2026-10-13T12:57:05 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 11 | 16 | 0.05 | 64.0 | 83.5 | 5.02 |
| 2026-10-13T12:57:06 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 11 | 32 | 0.01 | 36.6 | 63.6 | 1.05 |
| 2026-10-13T12:57:06 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 11 | 32 | 0.05 | 60.3 | 83.5 | 5.06 |
| 2026-10-13T12:57:06 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 11 | 64 | 0.01 | 32.9 | 63.6 | 1.1 |
| 2026-10-13T12:57:06 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 11 | 64 | 0.05 | 56.5 | 83.5 | 5.11 |
| 2026-10-13T12:57:06 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 15 | 16 | 0.01 | 48.4 | 69.2 | 1.03 |
| 2026-10-13T12:57:06 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 15 | 16 | 0.05 | 72.3 | 87.1 | 5.02 |
| 2026-10-13T12:57:07 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 15 | 32 | 0.01 | 42.7 | 69.2 | 1.05 |
| 2026-10-13T12:57:07 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 15 | 32 | 0.05 | 68.0 | 87.1 | 5.06 |
| 2026-10-13T12:57:07 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 15 | 64 | 0.01 | 39.0 | 69.2 | 1.11 |
| 2026-10-13T12:57:07 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 15 | 64 | 0.05 | 63.9 | 87.1 | 5.11 |
| 2026-10-13T12:57:07 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 19 | 16 | 0.01 | 40.3 | 59.7 | 1.03 |
| 2026-10-13T12:57:07 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 19 | 16 | 0.05 | 67.2 | 81.9 | 5.03 |
| 2026-10-13T12:57:08 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 19 | 32 | 0.01 | 37.3 | 59.7 | 1.06 |
| 2026-10-13T12:57:08 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 19 | 32 | 0.05 | 64.5 | 81.9 | 5.06 |
| 2026-10-13T12:57:08 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 19 | 64 | 0.01 | 33.5 | 59.7 | 1.11 |
| 2026-10-13T12:57:08 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 19 | 64 | 0.05 | 60.7 | 81.9 | 5.14 |
| 2026-10-13T12:57:08 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 23 | 16 | 0.01 | 51.5 | 66.1 | 1.03 |
| 2026-10-13T12:57:08 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 23 | 16 | 0.05 | 74.8 | 85.7 | 5.03 |
| 2026-10-13T12:57:08 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 23 | 32 | 0.01 | 49.1 | 66.1 | 1.06 |
| 2026-10-13T12:57:08 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 23 | 32 | 0.05 | 72.8 | 85.7 | 5.05 |
| 2026-10-13T12:57:09 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 23 | 64 | 0.01 | 46.6 | 66.1 | 1.12 |
| 2026-10-13T12:57:09 | eceubuntu2 | NVIDIA GeForce RTX 2080 Ti | Qwen/Qwen3.5-2B | 32768 | 23 | 64 | 0.05 | 70.1 | 85.7 | 5.13 |
