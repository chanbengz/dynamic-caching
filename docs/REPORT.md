# Reverse Engineering Dynamic Caching on Apple M4 GPU (AGX G16G)

See the full formatted analysis and experiment tables in this report. All probes can be built and run directly on an Apple M4 machine (`ssh macm4`) via `make`.

## Key Findings Summary

- **Target Hardware:** Apple M4 (`t8132`, `AGXAcceleratorG16G`, 10 GPU cores, Apple GPU Family 9, macOS 15.5).
- **Dual-Slice Unified L1 (`384 KB`/core = `2 × 192 KB`, `3.75 MiB` chip-wide):**
  - Each core contains two `192 KB` slices (`128 sets × 12 ways × 128 B` lines, `44.0 ns` device/constant/TG hit, `40.5 ns` thread-stack hit) selected by **`SliceID = VA[19] ^ VA[20] ^ VA[21]`** (512 KB blocks).
  - Contiguous buffers `< 512 KB` hit only one slice (`192 KB`), while dual-slice striping sustains **`384 KB`/core** and **`3,840 KB` (`3.75 MiB`)** across all 10 cores simultaneously at `44.11 ns`.
  - **Shared GPU L2:** `2 MiB` (`32,768 × 64 B` lines, `~87–95 ns`), backed by UMA DRAM (`~250–280 ns`).
  - **Hard L1 Floor:** `32 KB` per slice (`64 KB`/core) is guaranteed even under extreme VGPR or stack pressure.
- **VGPRs vs. Unified L1 (`384 KB` Shared Pool + Instant Warp-Exit Reclamation):**
  - Decoded from compiled `applegpu_g16g` `__GPU_METADATA` (`build/dump_agx`): hardware 32-bit VGPRs scale up to a hard cap of **`96` × 32-bit VGPRs/thread** (`24, 40, 56, 72, 88, 96`), beyond which the compiler adds a +24 B spill descriptor and spills (`64 / 144 / 352 B/thread`).
  - Active VGPRs are allocated **statically per warp at dispatch** (not per-branch) and obey:
    `L1_per_slice = max(32 KB, min(192 KB, 384 KB - VGPR_active_KB))`
  - Immediately upon warp exit (`mode 3`), VGPR SRAM is **reclaimed back into L1** mid-threadgroup (`32 KB -> ~184–192 KB`).
- **Threadgroup Memory (Static `80 KB/core` Reservation + On-Demand Cache-Line Allocation):**
  - Dispatch enforces a static **`80 KB/core`** reservation (`floor(80 / tg_kb)` concurrent TGs/core) regardless of whether TG memory is touched (`reserve` in `US20210271606A1`).
  - Physical L1 capacity is untouched when TG memory is declared-only (`192 KB`), and shrinks smoothly at ≤ 1 KB / cache-line granularity upon first write (`192 KB - TG_touched`), pinned until TG exit.
- **Thread-Private Stack & Spills (100% On-Demand, Zero Static Occupancy Loss):**
  - Declaring `64 KB/thread` stack preserves full **`96.0 warps/core`** peak resident occupancy (zero static reservation).
  - Skipping a heavy-spill branch (`peak_v160`, `352 B/thr` spill) boosts peak resident occupancy by **+50% to +63%** (`53.6 -> 87.2 warps/core` at 256 thr/TG; `64 -> 96 warps/core` at 1024 thr/TG).
  - Cold bulk stack writes show a **10× cold-allocation spike** (`3.3 μs -> 32.8 μs` extra over warm overwrites across 10 cores) when aggregate footprint crosses the per-core on-chip SRAM boundary (`2.5 MB -> 5.0 MB`), scaling to `54.2 μs` at `640 MB`.
  - Unlike Patent `[0029]` (`translate-no-map`), reading unwritten stack still allocates lines in L1 and shrinks device L1 identically to writing.

## Quick Build & Run on `macm4`

```sh
make
./build/counter
./build/m4_cache_map --stride 128
./build/m4_cache_fine
./build/m4_sram_probe
./build/m4_dynamic_dissect
./build/m4_private_paging
./build/m4_paging_and_pool
./build/m4_topology_occ
./build/m4_slice_map
./build/m4_final_verify
./build/m4_occ_exact
./build/dump_agx build/m4_dynamic_dissect.metallib /tmp/m4_dissect.binarchive
```
