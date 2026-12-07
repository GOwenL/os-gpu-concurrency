# Hasil eksperimen

Lingkungan: `{"torch": "2.14.1+cu130", "cuda": "13.0", "cpu_count": 2, "ram_gb": 13.6, "gpu": "Tesla T4, 15360 MiB, 580.82.07"}`

## Tabel 1. Perbandingan strategi (baseline: bs=64, fp32)

| Strategi | Worker | Makespan (s) | Speedup | Startup (s) | VRAM naik nvidia-smi (MiB) | VRAM total nvidia-smi (MiB) | Peak allocated torch (MiB) | GPU util (%) | CPU (%) | Latensi prio-0 (s) | Latensi rata-rata (s) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| sequential | 1 | 35.5 | 1.00x | 0.3 | 4163 | 4163 | 700 | 34.0 | 61.0 | 7.0 | 19.6 |
| threading | 3 | 24.3 | 1.46x | 0.3 | 4233 | 4233 | 1020 | 46.8 | 81.3 | 9.1 | 15.7 |
| multiprocessing | 2 | 30.0 | 1.18x | 4.4 | 4389 | 4389 | 1310 | 37.2 | 87.5 | 7.8 | 18.4 |


## Tabel 2. Ablasi optimasi (sequential)

| Varian | Makespan (s) | Peak allocated (MiB) | Peak reserved (MiB) | Reserved setelah task (MiB) | Rata-rata VRAM naik smi (MiB) | Penurunan peak allocated |
|---|---|---|---|---|---|---|
| baseline | 36.3 | 700 | 3998 | 2016 | 1859 | 0% |
| batch_32 | 37.9 | 475 | 2176 | 1105 | 1117 | 32% |
| amp_fp16 | 27.4 | 469 | 2184 | 1117 | 975 | 33% |
| release_cache | 36.8 | 700 | 944 | 62 | 483 | 0% |
| decode_cache | 18.7 | 700 | 3998 | 2016 | 2082 | 0% |
| dedup | 32.8 | 692 | 3732 | 2031 | 1761 | 1% |
| semua | 10.7 | 340 | 492 | 110 | 335 | 51% |


## Tabel 3. Sebelum vs sesudah optimasi (bs=32, AMP, release, decode cache, dedup)

| Strategi | Waktu sebelum (s) | Waktu sesudah (s) | Hemat waktu | VRAM naik sebelum (MiB) | VRAM naik sesudah (MiB) | Hemat VRAM |
|---|---|---|---|---|---|---|
| sequential | 35.5 | 10.3 | 71% | 4163 | 661 | 84% |
| threading | 24.3 | 9.6 | 61% | 4233 | 957 | 77% |
| multiprocessing | 30.0 | 10.1 | 66% | 4389 | 1117 | 75% |


## Tabel 4. Failure handling (task gagal tidak mengganggu task lain)


**threading**

| Task | Prio | Status (error flag) | Batch dipakai | Device | Latensi (s) | Error |
|---|---|---|---|---|---|---|
| infer-A | 0 | ok | 64 | cuda | 9.0 | - |
| infer-A-dup | 0 | ok | 64 | cuda | 10.7 | - |
| train-1 | 1 | ok | 64 | cuda | 12.5 | - |
| train-2 | 1 | ok | 64 | cuda | 17.4 | - |
| corrupt-input | 1 | failed_invalid_data | - | cuda | 17.4 | InvalidDataError: 32/32 file tidak terbaca |
| infer-B | 1 | ok | 64 | cuda | 17.9 | - |
| train-3 | 2 | ok | 64 | cuda | 31.5 | - |
| train-4 | 2 | ok | 64 | cuda | 32.7 | - |
| oom-large-batch | 1 | recovered_oom | 1024 | cuda | 45.1 | - |


**multiprocessing**

| Task | Prio | Status (error flag) | Batch dipakai | Device | Latensi (s) | Error |
|---|---|---|---|---|---|---|
| infer-A-dup | 0 | ok | 64 | cuda | 8.7 | - |
| infer-A | 0 | ok | 64 | cuda | 8.7 | - |
| train-1 | 1 | ok | 64 | cuda | 19.2 | - |
| train-2 | 1 | ok | 64 | cuda | 19.4 | - |
| infer-B | 1 | ok | 64 | cuda | 23.8 | - |
| corrupt-input | 1 | failed_invalid_data | - | cuda | 23.8 | InvalidDataError: 32/32 file tidak terbaca |
| train-3 | 2 | ok | 64 | cuda | 35.0 | - |
| oom-large-batch | 1 | recovered_oom | 1024 | cuda | 46.1 | - |
| train-4 | 2 | ok | 64 | cuda | 46.3 | - |
