# Automatic Per-GPU Calibration & Fault Ratchet (`nvdriver-tune`)

`nvdriver-tune` is a pure-Rust, zero-dependency companion binary (`src/tools/nvdriver-tune`) installed alongside `nvidia_rs` by `./install.sh` (disable with `AUTO_TUNE=0 ./install.sh` or `NVDRIVER_AUTO_TUNE=0 ./install.sh`).

## How it works without hampering UX

1. **Instant boot (0 ms delay):**
   - Known GPUs with hardware-bound identity (PCIe DSN or GPU UUID) have their saved per-card ceilings applied immediately to `/sys/module/nvidia_rs/parameters/*_ndiv_map` at service start, skipping no-op writes and syncing downward if the driver already performed an autonomous HBM backoff.
   - New/unprofiled GPUs start at the kernel's safe all-bin defaults (`877.5 MHz` HBM / `1290 MHz` core on V100) so workloads can run right away.
   - GP100, GA100, other families without live clock apply + readback, and BDF-only devices without DSN/UUID remain inventory-only so untested or slot-swapped ceilings are never saved or restored.
2. **Idle-only, yield-on-use calibration (~10–15 s once per physical card):**
   - Identifies each card by hardware **PCIe Device Serial Number (DSN)** (falling back to GPU UUID; BDF-only devices are shown in `status` without persisting silicon ceilings), so profiles stay attached to the physical silicon even if cards move across PCIe slots (retiring the old slot's sysfs entry).
   - Only calibrates a GPU when its `/dev/nvidia<N>` minor is known, **zero active workload processes** hold it open (`nvidia-persistenced` is recognized via its system executable path), and live hwmon reports GPU utilization `<= 5%` and temperature `< 80 °C`. Missing telemetry is treated as busy, never idle.
   - Embeds two PTX 6.0 microkernels (loaded via `dlopen("libcuda.so.1")` with zero link-time CUDA or `nvcc` dependency) using bounded event-polling synchronization:
     - **HBM streaming write+verify (`hbm_stream_verify`):** steps down the GV100 HBM ladder (`82 → 78 → 74 → 70 → 67 → 65`), verifying live hwmon `mem_clock_mhz` matches the requested rung before certifying, plus data integrity, NVML ECC deltas (per-counter validity), and `/dev/kmsg` Xid/backoff events.
     - **SM LRF + FMA stress (`sm_lrf_fma_stress`):** steps down the P0 GPC ladder (`190 → 184 → 180 → 172` when `v100_pmu_volt=1`, capped at `172` when `v100_pmu_volt=0`), verifying live hwmon `gpc_clock_mhz` reached the requested rung and checking a bounded contractive FMA recurrence against the CPU reference.
   - Yields immediately if any user process opens the GPU or temperature reaches `80 °C` (or becomes unavailable), restoring the prior map entry without blacklisting the rung and keeping explicit recovery state if restoration fails.
3. **Crash-safe breadcrumb state machine:**
   - Before raising a clock rung during calibration, `nvdriver-tune` atomically writes (`open parent dir` + `write` + `fsync` + `rename` + `dir fsync`) `testing_domain` and `testing_ndiv` to `/var/lib/nvdriver/profiles.conf`.
   - If a severely marginal card causes a panic/reset mid-probe, on the next boot `nvdriver-tune` reconciles the breadcrumb, permanently blacklists that rung and above for that hardware ID, and drops to the next lower allowed rung (or marks `failed` and removes any override if the floor rung itself crashed).
4. **Live `/dev/kmsg` fault ratchet:**
   - In `watch` mode (run by `nvdriver-tune.service` at `Nice=19` / `IOSchedulingClass=idle`), `nvdriver-tune` requires `/dev/kmsg` access and tails `NVRM: Xid` (`PCI:` and `GPU:0x...` forms for Xids `13`, `48`, `63`, `64`, `94`, `95`) plus `GV100 HBM2 adaptive backoff` / PLL lock failures.
   - On multi-GPU systems, unattributed HBM backoff/PLL logs without a PCI BDF are never guessed from clocks or shared NDIVs.
   - When an attributed GPU faults under a real workload, `nvdriver-tune` persists the demotion durably to `/var/lib/nvdriver/profiles.conf` first and then steps that card down live via sysfs.
5. **Respects manual overrides and opt-out:**
   - Explicit non-default settings in `/etc/modprobe.d/*.conf` (including `v100_p0_gpc_ndiv=0`, non-zero `*_hbm_ndiv`, and explicit or domainless wildcard `*_map=...` entries) are detected and left untouched.
   - Set `NVDRIVER_AUTO_TUNE=0` in the environment, in `/etc/default/nvdriver-tune` (canonical `KEY=VALUE` lines with optional matching quotes; no inline comments), or run `AUTO_TUNE=0 ./install.sh` / `NVDRIVER_AUTO_TUNE=0 ./install.sh` to opt out. The installer persists explicit opt-outs to `/etc/default/nvdriver-tune`, preserves them on plain reinstalls, and stops and verifies `nvdriver-tune.service` is disabled (aborting if an existing unit cannot be disabled).

## CLI commands

```sh
nvdriver-tune status                        # Inspect discovered GPUs, live telemetry, and saved profiles
sudo nvdriver-tune apply                    # Apply saved profiles to live sysfs maps immediately
sudo nvdriver-tune calibrate [--gpu BDF|ID] # Calibrate unprofiled idle GPU(s) (add --force to re-bin)
sudo nvdriver-tune watch [--gpu BDF|ID]     # Daemon mode (used by nvdriver-tune.service)
sudo nvdriver-tune reset [--gpu BDF|ID]     # Clear saved profile(s) and live sysfs overrides
```
