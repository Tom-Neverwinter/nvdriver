//! Orchestrator for profile application, idle-only calibration, and live fault ratcheting.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::io;
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use crate::bench::{self, ProbeOutcome};
use crate::gpu::{
    discover_gpus_in, normalize_bdf, pci_gpu_id_of_bdf, read_hwmon_sample, DiscoveredGpu,
    GpuFamily, HwmonSample,
};
use crate::kmsg::{FaultEvent, FaultKind, KmsgTail};
use crate::profile::{
    now_epoch, ClockDomain, GpuProfile, ProfileStatus, ProfileStore, RestoreTarget,
    SaveAtomicError, StateLock,
};
use crate::sys;
use crate::sysfs::{
    is_gpu_open_by_other_process, load_modprobe_overrides, read_param, read_v100_pmu_volt,
    write_param_classified, BdfClockMap, ManualOverrides, SysfsWriteError, MODPROBE_DIR,
    SYSFS_PARAMS_DIR,
};

pub const MAX_PROBE_TEMP_C: u32 = 80;
pub const MAX_IDLE_UTIL_PCT: u32 = 5;
/// Half of the smallest GV100 HBM rung gap (`67 - 65 = 27 MHz`) is 13.5 MHz -> ±10 MHz uniquely
/// distinguishes every HBM rung.
pub const HBM_CLOCK_TOL_MHZ: f32 = 10.0;
/// Half of the smallest GV100 GPC rung gap (`184 - 180 = 30 MHz`) is 15 MHz -> ±12 MHz uniquely
/// distinguishes every GPC rung.
pub const GPC_CLOCK_TOL_MHZ: f32 = 12.0;

/// Returns true if `gpu` matches an optional `--gpu <bdf|id>` CLI filter.
pub fn matches_gpu_filter(gpu: &DiscoveredGpu, filter: Option<&str>) -> bool {
    let Some(target) = filter else {
        return true;
    };
    if gpu.id == target || gpu.bdf == target {
        return true;
    }
    normalize_bdf(target).is_some_and(|b| b == gpu.bdf)
}

/// Returns true if persisted `prof` matches an optional `--gpu <bdf|id>` filter given the current
/// discovered GPU inventory.
///
/// Explicit hardware ID filters (`dsn:...` / `uuid:...`) always select that profile even if the
/// card moved or is offline. BDF filters resolve to the current occupant of that slot first so a
/// historical `last_bdf` cannot match a moved-away card when another GPU now occupies that slot;
/// only when the slot is currently empty does a BDF filter fall back to `prof.last_bdf`.
pub fn matches_profile_filter(
    prof: &GpuProfile,
    gpus: &[DiscoveredGpu],
    filter: Option<&str>,
) -> bool {
    let Some(target) = filter else {
        return true;
    };
    if prof.id == target {
        return true;
    }
    if let Some(norm_bdf) = normalize_bdf(target) {
        if let Some(occupant) = gpus.iter().find(|g| g.bdf == norm_bdf) {
            return prof.id == occupant.id;
        }
        return prof.last_bdf == norm_bdf;
    }
    gpus.iter()
        .any(|g| g.id == prof.id && matches_gpu_filter(g, Some(target)))
}

/// Injectable system/hardware backend so every calibration & ratchet path is 100% unit-testable.
pub trait TuneBackend {
    fn discover_gpus(&self) -> Vec<DiscoveredGpu>;
    fn manual_overrides(&self) -> ManualOverrides;
    fn v100_pmu_volt_enabled(&self) -> bool;
    fn read_hwmon(&self, bdf: &str) -> HwmonSample;
    fn is_gpu_busy(&self, gpu: &DiscoveredGpu) -> bool;
    fn read_sysfs_map(&self, param: &str) -> io::Result<BdfClockMap>;
    fn write_sysfs_map(
        &mut self,
        param: &str,
        entries: &BdfClockMap,
    ) -> Result<(), SysfsWriteError>;
    fn drain_kmsg_events(&mut self) -> Vec<FaultEvent>;
    fn requeue_kmsg_events(&mut self, events: Vec<FaultEvent>);
    fn settle_clock_change(&mut self, gpu: &DiscoveredGpu, domain: ClockDomain, target_ndiv: u16);
    fn probe_hbm(&mut self, gpu: &DiscoveredGpu, ndiv: u16, multi_gv100: bool) -> ProbeOutcome;
    fn probe_gpc(&mut self, gpu: &DiscoveredGpu, ndiv: u16, multi_gv100: bool) -> ProbeOutcome;
}

/// Real Linux backend backed by sysfs, procfs, `/dev/kmsg`, and dynamic `libcuda.so.1`.
pub struct LinuxBackend {
    pub sys_pci_root: PathBuf,
    pub proc_root: PathBuf,
    pub params_dir: PathBuf,
    pub modprobe_dir: PathBuf,
    pub dry_run: bool,
    pub hbm_probe_duration: Duration,
    pub sm_probe_duration: Duration,
    pub settle_duration: Duration,
    kmsg: Option<KmsgTail>,
    kmsg_open_err: Option<String>,
    /// Events drained during a probe that belong to other GPUs (or unattributed multi-GPU events)
    /// and must be forwarded to the live fault handler instead of dropped.
    pending_kmsg: VecDeque<FaultEvent>,
    my_pid: u32,
}

impl LinuxBackend {
    pub fn new(dry_run: bool) -> Self {
        let (kmsg, kmsg_open_err) = match KmsgTail::open_at_end() {
            Ok(tail) => (Some(tail), None),
            Err(e) => (None, Some(e.to_string())),
        };
        Self {
            sys_pci_root: PathBuf::from("/sys/bus/pci/devices"),
            proc_root: PathBuf::from("/proc"),
            params_dir: PathBuf::from(SYSFS_PARAMS_DIR),
            modprobe_dir: PathBuf::from(MODPROBE_DIR),
            dry_run,
            hbm_probe_duration: Duration::from_millis(1500),
            sm_probe_duration: Duration::from_millis(2000),
            settle_duration: Duration::from_millis(2500),
            kmsg,
            kmsg_open_err,
            pending_kmsg: VecDeque::new(),
            my_pid: sys::current_pid(),
        }
    }

    /// Ensures `/dev/kmsg` is open for live watch mode, failing with the open error if unavailable.
    pub fn ensure_kmsg(&mut self) -> io::Result<()> {
        if self.kmsg.is_some() {
            return Ok(());
        }
        match KmsgTail::open_at_end() {
            Ok(tail) => {
                self.kmsg = Some(tail);
                self.kmsg_open_err = None;
                Ok(())
            }
            Err(e) => {
                self.kmsg_open_err = Some(e.to_string());
                Err(io::Error::new(
                    e.kind(),
                    format!("cannot open /dev/kmsg for live fault monitoring: {e}"),
                ))
            }
        }
    }

    fn pull_raw_kmsg(&mut self) -> Vec<FaultEvent> {
        let mut out: Vec<FaultEvent> = self.pending_kmsg.drain(..).collect();
        if let Some(tail) = self.kmsg.as_mut() {
            out.extend(tail.drain_events());
        }
        out
    }

    /// Checks for a fault matching the active probe on `bdf` while preserving any events for other
    /// GPUs (or unattributed multi-GPU events) in `self.pending_kmsg` for the live handler.
    fn check_gpu_fault(
        &mut self,
        bdf: &str,
        domain: ClockDomain,
        multi_gv100: bool,
    ) -> Option<String> {
        let events = self.pull_raw_kmsg();
        let target_gpu_id = pci_gpu_id_of_bdf(bdf);
        let mut iter = events.into_iter();
        let mut fault_reason = None;

        while let Some(ev) = iter.next() {
            let attributed_to_this = if let Some(ref ev_bdf) = ev.bdf {
                ev_bdf == bdf
            } else if let Some(ev_gid) = ev.gpu_id {
                target_gpu_id.is_some_and(|gid| gid == ev_gid)
            } else {
                // Unattributed HBM backoff / PLL lock failure: only attribute to this card when
                // it is the sole GV100 in the system.
                !multi_gv100 && domain == ClockDomain::Hbm
            };

            if !attributed_to_this {
                self.pending_kmsg.push_back(ev);
                continue;
            }

            let matched = match ev.kind {
                FaultKind::SmFault { xid } => {
                    Some(format!("kernel Xid {xid} (SM fault) during probe"))
                }
                FaultKind::HbmEccXid { xid } => {
                    Some(format!("kernel Xid {xid} (HBM ECC) during probe"))
                }
                FaultKind::HbmAdaptiveBackoff { from_ndiv, to_ndiv }
                    if domain == ClockDomain::Hbm =>
                {
                    Some(format!(
                        "kernel HBM adaptive backoff ({from_ndiv} -> {to_ndiv})"
                    ))
                }
                FaultKind::HbmLockFailed { ndiv } if domain == ClockDomain::Hbm => {
                    Some(format!("kernel HBM PLL lock failed at NDIV {ndiv}"))
                }
                _ => None,
            };

            if let Some(reason) = matched {
                fault_reason = Some(reason);
                // Preserve any remaining drained events for the live handler.
                self.pending_kmsg.extend(iter);
                break;
            } else {
                // Event belonged to another domain on this GPU; keep for the live handler.
                self.pending_kmsg.push_back(ev);
            }
        }
        fault_reason
    }
}

impl TuneBackend for LinuxBackend {
    fn discover_gpus(&self) -> Vec<DiscoveredGpu> {
        discover_gpus_in(
            &self.sys_pci_root,
            &self.proc_root.join("driver/nvidia/gpus"),
        )
    }

    fn manual_overrides(&self) -> ManualOverrides {
        load_modprobe_overrides(&self.modprobe_dir)
    }

    fn v100_pmu_volt_enabled(&self) -> bool {
        read_v100_pmu_volt(&self.params_dir)
    }

    fn read_hwmon(&self, bdf: &str) -> HwmonSample {
        read_hwmon_sample(&self.sys_pci_root, bdf)
    }

    /// Distinguishes unknown from idle: missing device minor, unreadable `/proc`, missing
    /// temperature, or missing GPU utilization are treated as busy (unsafe to probe).
    fn is_gpu_busy(&self, gpu: &DiscoveredGpu) -> bool {
        if bench::is_gpu_teardown_pending(&gpu.bdf) {
            return true;
        }
        let Some(minor) = gpu.minor else {
            return true;
        };
        if is_gpu_open_by_other_process(&self.proc_root, minor, self.my_pid) {
            return true;
        }
        let hw = self.read_hwmon(&gpu.bdf);
        let Some(temp_c) = hw.temp_c else {
            return true;
        };
        if temp_c >= MAX_PROBE_TEMP_C {
            return true;
        }
        let Some(util_pct) = hw.gpu_util_pct else {
            return true;
        };
        util_pct > MAX_IDLE_UTIL_PCT
    }

    fn read_sysfs_map(&self, param: &str) -> io::Result<BdfClockMap> {
        let raw = read_param(&self.params_dir, param)?;
        Ok(BdfClockMap::parse(&raw))
    }

    fn write_sysfs_map(
        &mut self,
        param: &str,
        entries: &BdfClockMap,
    ) -> Result<(), SysfsWriteError> {
        let formatted = entries
            .format_checked()
            .map_err(SysfsWriteError::rejected)?;
        if self.dry_run {
            eprintln!("nvdriver-tune [dry-run]: {param} = \"{formatted}\"");
            return Ok(());
        }
        write_param_classified(&self.params_dir, param, &formatted)
    }

    fn drain_kmsg_events(&mut self) -> Vec<FaultEvent> {
        self.pull_raw_kmsg()
    }

    fn requeue_kmsg_events(&mut self, events: Vec<FaultEvent>) {
        // Prepend preserved events ahead of any newer queued events to maintain chronological order.
        for ev in events.into_iter().rev() {
            self.pending_kmsg.push_front(ev);
        }
    }

    fn settle_clock_change(&mut self, gpu: &DiscoveredGpu, domain: ClockDomain, target_ndiv: u16) {
        if self.dry_run || self.settle_duration.is_zero() {
            return;
        }
        match domain {
            ClockDomain::Hbm => {
                // GV100 applies live HBM map writes on its next quiescent 1 Hz tick; poll hwmon
                // up to `settle_duration` so we catch the applied clock without wasting time.
                let expected = gpu.family.hbm_ndiv_to_mhz(target_ndiv);
                let deadline = Instant::now() + self.settle_duration;
                while Instant::now() < deadline {
                    if let Some(mhz) = self.read_hwmon(&gpu.bdf).mem_clock_mhz {
                        if (mhz as f32 - expected).abs() <= HBM_CLOCK_TOL_MHZ {
                            break;
                        }
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
            ClockDomain::Gpc => {
                // P0 GPC takes effect when the SM probe wakes the GPU from idle; short settle only.
                thread::sleep(self.settle_duration.min(Duration::from_millis(250)));
            }
            ClockDomain::None => {}
        }
    }

    fn probe_hbm(&mut self, gpu: &DiscoveredGpu, ndiv: u16, multi_gv100: bool) -> ProbeOutcome {
        self.run_probe_domain(gpu, ndiv, ClockDomain::Hbm, multi_gv100)
    }

    fn probe_gpc(&mut self, gpu: &DiscoveredGpu, ndiv: u16, multi_gv100: bool) -> ProbeOutcome {
        self.run_probe_domain(gpu, ndiv, ClockDomain::Gpc, multi_gv100)
    }
}

fn probe_busy_guard(
    proc_root: &Path,
    sys_pci: &Path,
    bdf: &str,
    minor: Option<u32>,
    my_pid: u32,
) -> bool {
    minor.is_none_or(|m| is_gpu_open_by_other_process(proc_root, m, my_pid))
        || read_hwmon_sample(sys_pci, bdf)
            .temp_c
            .is_none_or(|t| t >= MAX_PROBE_TEMP_C)
}

impl LinuxBackend {
    fn run_probe_domain(
        &mut self,
        gpu: &DiscoveredGpu,
        ndiv: u16,
        domain: ClockDomain,
        multi_gv100: bool,
    ) -> ProbeOutcome {
        if self.dry_run {
            return ProbeOutcome::Passed { metric: 0.0 };
        }
        // Do NOT discard kmsg here: faults emitted during `settle_clock_change` (such as PLL
        // lock failures) must be seen by `check_gpu_fault`.
        let sys_pci = self.sys_pci_root.clone();
        let proc_root = self.proc_root.clone();
        let minor = gpu.minor;
        let my_pid = self.my_pid;
        let bdf = gpu.bdf.clone();
        let clk_sys_pci = self.sys_pci_root.clone();
        let clk_bdf = gpu.bdf.clone();
        let is_busy = || probe_busy_guard(&proc_root, &sys_pci, &bdf, minor, my_pid);
        match domain {
            ClockDomain::Hbm => bench::run_hbm_probe(
                &bdf,
                self.hbm_probe_duration,
                gpu.family.hbm_ndiv_to_mhz(ndiv),
                HBM_CLOCK_TOL_MHZ,
                is_busy,
                || self.check_gpu_fault(&bdf, ClockDomain::Hbm, multi_gv100),
                || read_hwmon_sample(&clk_sys_pci, &clk_bdf).mem_clock_mhz,
            ),
            ClockDomain::Gpc => bench::run_sm_probe(
                &bdf,
                self.sm_probe_duration,
                gpu.family.gpc_ndiv_to_mhz(ndiv),
                GPC_CLOCK_TOL_MHZ,
                is_busy,
                || self.check_gpu_fault(&bdf, ClockDomain::Gpc, multi_gv100),
                || read_hwmon_sample(&clk_sys_pci, &clk_bdf).gpc_clock_mhz,
            ),
            ClockDomain::None => ProbeOutcome::Unavailable,
        }
    }
}

/// Summary of actions taken by an apply / calibrate / watch cycle.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RunReport {
    pub reconciled_crashes: usize,
    pub applied_gpus: usize,
    pub calibrated_gpus: usize,
    pub skipped_busy: usize,
    pub demotions: usize,
}

fn save_if_enabled(store: &ProfileStore, state_path: Option<&Path>) -> io::Result<()> {
    if let Some(p) = state_path {
        store.save_atomic(p)?;
    }
    Ok(())
}

fn save_if_enabled_classified(
    store: &ProfileStore,
    state_path: Option<&Path>,
) -> Result<(), SaveAtomicError> {
    if let Some(p) = state_path {
        store.save_atomic_classified(p)?;
    }
    Ok(())
}

/// Applies `target` (`RestoreTarget::Set(v)` preserves explicit `0`, `RestoreTarget::Remove`
/// deletes the exact BDF entry) into `param`, preserving all other entries and skipping no-op
/// writes unless `force_write`.
fn update_single_gpu_param_classified<B: TuneBackend>(
    backend: &mut B,
    param: &str,
    bdf: &str,
    target: RestoreTarget,
    force_write: bool,
) -> Result<(), SysfsWriteError> {
    let mut map = backend
        .read_sysfs_map(param)
        .map_err(SysfsWriteError::rejected)?;
    let before = map.clone();
    match target {
        RestoreTarget::Set(v) => map.set_exact(bdf, v).map_err(SysfsWriteError::rejected)?,
        RestoreTarget::Remove => {
            map.remove_exact(bdf);
        }
    }
    if !force_write && map == before {
        return Ok(());
    }
    backend.write_sysfs_map(param, &map)
}

fn update_single_gpu_param<B: TuneBackend>(
    backend: &mut B,
    param: &str,
    bdf: &str,
    target: RestoreTarget,
    force_write: bool,
) -> io::Result<()> {
    update_single_gpu_param_classified(backend, param, bdf, target, force_write)
        .map_err(|e| e.io_error)
}

fn restore_target_from_opt(val: Option<u16>) -> RestoreTarget {
    match val {
        Some(v) => RestoreTarget::Set(v),
        None => RestoreTarget::Remove,
    }
}

/// Reconciles any crash breadcrumbs left from an interrupted probe, retries pending restores,
/// retires stale BDF map entries when a profiled card moved slots, updates metadata for GPUs
/// with stable hardware identity, and applies saved per-GPU ceilings without overriding driver
/// autonomous HBM backoff.
pub fn reconcile_and_apply<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
) -> io::Result<RunReport> {
    reconcile_and_apply_filtered(backend, store, state_path, None)
}

/// Same as [`reconcile_and_apply`], scoped strictly to `filter_gpu` when provided so a single-GPU
/// `calibrate --gpu` / `watch --gpu` invocation never alters other GPUs' profiles or sysfs entries.
pub fn reconcile_and_apply_filtered<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    filter_gpu: Option<&str>,
) -> io::Result<RunReport> {
    let mut report = RunReport::default();
    let gpus = backend.discover_gpus();
    let overrides = backend.manual_overrides();
    let pmu_volt = backend.v100_pmu_volt_enabled();

    let mut dirty = false;
    for prof in store.profiles.values_mut() {
        if !matches_profile_filter(prof, &gpus, filter_gpu) {
            continue;
        }
        if prof.reconcile_crash_breadcrumb(pmu_volt) {
            report.reconciled_crashes += 1;
            dirty = true;
            eprintln!(
                "nvdriver-tune: recovered crash breadcrumb for {} (status={}, hbm_ndiv={}, gpc_ndiv={})",
                prof.id,
                prof.status.as_str(),
                prof.hbm_ndiv,
                prof.gpc_ndiv
            );
        }
    }

    // Persist old BDFs durably in `pending_retire_bdfs` (appending, never overwriting unfinished
    // retirements across repeated moves) so retries still retire every stale entry.
    for gpu in &gpus {
        if !matches_gpu_filter(gpu, filter_gpu) {
            continue;
        }
        // Never persist or restore silicon profiles keyed solely by PCI slot (`bdf:...`).
        if !gpu.has_stable_identity() {
            continue;
        }
        let entry = store.profiles.entry(gpu.id.clone()).or_insert_with(|| {
            dirty = true;
            GpuProfile::new_for_gpu(gpu)
        });
        if entry.last_bdf != gpu.bdf || entry.pci_device != gpu.pci_device {
            if !entry.last_bdf.is_empty()
                && entry.last_bdf != gpu.bdf
                && !entry
                    .pending_retire_bdfs
                    .iter()
                    .any(|b| b == &entry.last_bdf)
            {
                entry.pending_retire_bdfs.push(entry.last_bdf.clone());
            }
            // If card moved back into a BDF that was pending retirement, cancel that retirement.
            entry.pending_retire_bdfs.retain(|b| b != &gpu.bdf);
            entry.touch_metadata(gpu);
            dirty = true;
        }
    }

    if dirty {
        save_if_enabled(store, state_path)?;
    }

    let (applied, synced_dirty) = apply_profiles_to_sysfs_inner(
        backend, store, &gpus, &overrides, pmu_volt, state_path, filter_gpu,
    )?;
    if synced_dirty {
        save_if_enabled(store, state_path)?;
    }
    report.applied_gpus = applied;
    Ok(report)
}

/// Writes active saved ceilings of currently discovered GPUs with stable hardware identity into
/// the corresponding sysfs `*_ndiv_map` parameters while:
/// - Respecting manual `/etc/modprobe.d` overrides (including domainless wildcards & `gpc=0`).
/// - Skipping GPUs without stable identity (`bdf:...`) or live-calibration support (GP100/GA100).
/// - Durably retiring stale BDF entries from moved cards per domain so an unprofiled successor never inherits them.
/// - Detecting autonomous driver HBM backoff (live clock < already-submitted map ceiling),
///   persisting the downward sync BEFORE writing sysfs and re-checking live clock before write.
/// - Tracking pending sysfs synchronization per clock domain (`pending_sync_hbm` / `pending_sync_gpc`).
/// - Skipping no-op map writes so `v100_hbm_ndiv_map_gen` is not bumped unnecessarily.
pub fn apply_profiles_to_sysfs<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    gpus: &[DiscoveredGpu],
    overrides: &ManualOverrides,
    pmu_volt_enabled: bool,
) -> io::Result<()> {
    let _ = apply_profiles_to_sysfs_inner(
        backend,
        store,
        gpus,
        overrides,
        pmu_volt_enabled,
        None,
        None,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn apply_profiles_to_sysfs_inner<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    gpus: &[DiscoveredGpu],
    overrides: &ManualOverrides,
    pmu_volt_enabled: bool,
    state_path: Option<&Path>,
    filter_gpu: Option<&str>,
) -> io::Result<(usize, bool)> {
    let mut initial_maps: BTreeMap<&'static str, BdfClockMap> = BTreeMap::new();
    let mut pending_maps: BTreeMap<&'static str, BdfClockMap> = BTreeMap::new();
    let mut force_write_params: BTreeSet<&'static str> = BTreeSet::new();
    let mut applied = 0usize;
    let mut store_dirty = false;
    let mut pre_write_dirty = false;
    // (gpu_id, clear_hbm_restore, clear_gpc_restore, clear_sync_hbm, clear_sync_gpc)
    let mut cleared_markers: Vec<(String, bool, bool, bool, bool)> = Vec::new();
    let mut retired_targets_done: Vec<(String, String)> = Vec::new();
    // Autonomous backoff sync targets to re-check against live clock right before map write.
    let mut backoff_sync_rechecks: Vec<(String, &'static str, u16, GpuFamily)> = Vec::new();

    let load_map = |param: &'static str,
                    initial: &mut BTreeMap<&'static str, BdfClockMap>,
                    pending: &mut BTreeMap<&'static str, BdfClockMap>,
                    backend: &B|
     -> io::Result<()> {
        if !pending.contains_key(param) {
            let cur = backend.read_sysfs_map(param)?;
            initial.insert(param, cur.clone());
            pending.insert(param, cur);
        }
        Ok(())
    };

    // 1. Retire durable `pending_retire_bdfs` entries per domain.
    let retire_targets: Vec<(String, GpuFamily, String)> = store
        .profiles
        .values()
        .filter(|p| matches_profile_filter(p, gpus, filter_gpu))
        .flat_map(|p| {
            p.pending_retire_bdfs
                .iter()
                .map(move |old| (p.id.clone(), p.family, old.clone()))
        })
        .collect();
    for (id, family, old_bdf) in &retire_targets {
        // Check successor ownership SEPARATELY for HBM and GPC AND only within the SAME kernel
        // map parameter (so a GP100/GA100 successor never blocks retiring a GV100 map entry).
        let successor_owns_hbm = gpus.iter().any(|g| {
            g.bdf == *old_bdf
                && g.id != *id
                && g.has_stable_identity()
                && g.family.hbm_map_param() == family.hbm_map_param()
                && store
                    .profiles
                    .get(&g.id)
                    .is_some_and(|p| p.hbm_ndiv != 0 || p.pending_restore_hbm.is_some())
        });
        let successor_owns_gpc = gpus.iter().any(|g| {
            g.bdf == *old_bdf
                && g.id != *id
                && g.has_stable_identity()
                && g.family.gpc_map_param() == family.gpc_map_param()
                && store
                    .profiles
                    .get(&g.id)
                    .is_some_and(|p| p.gpc_ndiv != 0 || p.pending_restore_gpc.is_some())
        });
        if !successor_owns_hbm {
            if let Some(hbm_param) = family.hbm_map_param() {
                if !overrides.is_locked(family.hbm_global_param(), Some(hbm_param), old_bdf) {
                    load_map(hbm_param, &mut initial_maps, &mut pending_maps, backend)?;
                    if let Some(map) = pending_maps.get_mut(hbm_param) {
                        map.remove_exact(old_bdf);
                    }
                }
            }
        }
        if !successor_owns_gpc {
            if let Some(gpc_param) = family.gpc_map_param() {
                if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), old_bdf) {
                    load_map(gpc_param, &mut initial_maps, &mut pending_maps, backend)?;
                    if let Some(map) = pending_maps.get_mut(gpc_param) {
                        map.remove_exact(old_bdf);
                    }
                }
            }
        }
        retired_targets_done.push((id.clone(), old_bdf.clone()));
    }

    // 2. Apply pending restores and verified saved ceilings for discovered GPUs.
    for gpu in gpus {
        if !matches_gpu_filter(gpu, filter_gpu) {
            continue;
        }
        if !gpu.has_stable_identity() || !gpu.family.supports_live_calibration() {
            continue;
        }
        let Some(prof) = store.profiles.get_mut(&gpu.id) else {
            continue;
        };
        if !prof.has_stable_identity() {
            continue;
        }

        let mut clear_hbm_restore = false;
        let mut clear_gpc_restore = false;
        let mut clear_sync_hbm = false;
        let mut clear_sync_gpc = false;
        let mut gpu_applied = false;

        if let Some(hbm_param) = gpu.family.hbm_map_param() {
            if !overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                if let Some(restore_target) = prof.pending_restore_hbm {
                    // Revalidate pending restore target against the post-recovery blacklist so
                    // crash recovery never reinstates a now-blacklisted rung (preserving Set(0)).
                    let effective_restore = match restore_target {
                        RestoreTarget::Set(v) if v > 0 && !prof.is_hbm_allowed(v) => {
                            if prof.hbm_ndiv > 0 && prof.is_hbm_allowed(prof.hbm_ndiv) {
                                RestoreTarget::Set(prof.hbm_ndiv)
                            } else {
                                RestoreTarget::Remove
                            }
                        }
                        other => other,
                    };
                    load_map(hbm_param, &mut initial_maps, &mut pending_maps, backend)?;
                    let map = pending_maps.get_mut(hbm_param).expect("loaded above");
                    match effective_restore {
                        RestoreTarget::Remove => {
                            map.remove_exact(&gpu.bdf);
                        }
                        RestoreTarget::Set(v) => {
                            map.set_exact(&gpu.bdf, v)?;
                        }
                    }
                    force_write_params.insert(hbm_param);
                    clear_hbm_restore = true;
                    if prof.pending_sync_hbm {
                        clear_sync_hbm = true;
                    }
                    gpu_applied = true;
                } else if prof.hbm_ndiv != 0 {
                    load_map(hbm_param, &mut initial_maps, &mut pending_maps, backend)?;
                    let cur_exact = initial_maps
                        .get(hbm_param)
                        .and_then(|m| m.exact_value(&gpu.bdf));
                    // Detect autonomous driver backoff — both on normal reconciliation (map already
                    // has `prof.hbm_ndiv`) AND when retrying a deferred `pending_sync_hbm` (so a
                    // deferred backoff retry cannot push a now-higher target over a newer backoff).
                    let mut observed_backoff = false;
                    if cur_exact == Some(prof.hbm_ndiv) || prof.pending_sync_hbm {
                        if let Some(live_mhz) = backend.read_hwmon(&gpu.bdf).mem_clock_mhz {
                            let expected = gpu.family.hbm_ndiv_to_mhz(prof.hbm_ndiv);
                            if (live_mhz as f32) < expected - HBM_CLOCK_TOL_MHZ {
                                observed_backoff = true;
                                if let Some(live_rung) =
                                    gpu.family.hbm_rung_for_mhz(live_mhz, HBM_CLOCK_TOL_MHZ)
                                {
                                    if live_rung < prof.hbm_ndiv {
                                        let old = prof.hbm_ndiv;
                                        if let Some(next) =
                                            prof.demote_hbm(Some(old), Some(live_rung))
                                        {
                                            eprintln!(
                                                "nvdriver-tune: detected autonomous driver HBM backoff on {} ({old} -> {next}, live {live_mhz} MHz); syncing profile downward",
                                                gpu.bdf
                                            );
                                            prof.pending_sync_hbm = true;
                                            pre_write_dirty = true;
                                            store_dirty = true;
                                            clear_sync_hbm = true;
                                            let map = pending_maps
                                                .get_mut(hbm_param)
                                                .expect("loaded above");
                                            if next == 0 {
                                                map.remove_exact(&gpu.bdf);
                                            } else {
                                                map.set_exact(&gpu.bdf, next)?;
                                                backoff_sync_rechecks.push((
                                                    gpu.bdf.clone(),
                                                    hbm_param,
                                                    next,
                                                    gpu.family,
                                                ));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !observed_backoff {
                        let map = pending_maps.get_mut(hbm_param).expect("loaded above");
                        map.set_exact(&gpu.bdf, prof.hbm_ndiv)?;
                        if prof.pending_sync_hbm {
                            force_write_params.insert(hbm_param);
                            clear_sync_hbm = true;
                        }
                        gpu_applied = true;
                    }
                }
            }
        }

        if let Some(gpc_param) = gpu.family.gpc_map_param() {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                if let Some(restore_target) = prof.pending_restore_gpc {
                    let effective_restore = match restore_target {
                        RestoreTarget::Set(v) if v > 0 && !prof.is_gpc_allowed(v) => {
                            if prof.gpc_ndiv > 0 && prof.is_gpc_allowed(prof.gpc_ndiv) {
                                RestoreTarget::Set(prof.gpc_ndiv)
                            } else {
                                RestoreTarget::Remove
                            }
                        }
                        other => other,
                    };
                    load_map(gpc_param, &mut initial_maps, &mut pending_maps, backend)?;
                    let map = pending_maps.get_mut(gpc_param).expect("loaded above");
                    match effective_restore {
                        RestoreTarget::Remove => {
                            map.remove_exact(&gpu.bdf);
                        }
                        RestoreTarget::Set(v) => {
                            map.set_exact(&gpu.bdf, v)?;
                        }
                    }
                    force_write_params.insert(gpc_param);
                    clear_gpc_restore = true;
                    if prof.pending_sync_gpc {
                        clear_sync_gpc = true;
                    }
                    gpu_applied = true;
                } else if prof.gpc_ndiv != 0 {
                    let capped = if !pmu_volt_enabled {
                        prof.gpc_ndiv.min(gpu.family.safe_gpc_ndiv())
                    } else {
                        prof.gpc_ndiv
                    };
                    load_map(gpc_param, &mut initial_maps, &mut pending_maps, backend)?;
                    let map = pending_maps.get_mut(gpc_param).expect("loaded above");
                    map.set_exact(&gpu.bdf, capped)?;
                    if prof.pending_sync_gpc {
                        force_write_params.insert(gpc_param);
                        clear_sync_gpc = true;
                    }
                    gpu_applied = true;
                }
            }
        }

        if gpu_applied {
            applied += 1;
        }
        if clear_hbm_restore || clear_gpc_restore || clear_sync_hbm || clear_sync_gpc {
            cleared_markers.push((
                gpu.id.clone(),
                clear_hbm_restore,
                clear_gpc_restore,
                clear_sync_hbm,
                clear_sync_gpc,
            ));
        }
    }

    // Persist any detected autonomous backoff demotion BEFORE changing the live sysfs map, so
    // an interruption or failed save cannot leave a lower map with a stale higher profile.
    if pre_write_dirty {
        save_if_enabled(store, state_path)?;
    }

    // Re-check live HBM clock right before submitting an autonomous-backoff sync write: if the
    // driver backed off even further while we were saving, do NOT submit the now-higher target.
    for (bdf, param, next_ndiv, family) in &backoff_sync_rechecks {
        if let Some(live_mhz) = backend.read_hwmon(bdf).mem_clock_mhz {
            let planned_mhz = family.hbm_ndiv_to_mhz(*next_ndiv);
            if (live_mhz as f32) < planned_mhz - HBM_CLOCK_TOL_MHZ {
                // Driver stepped even lower: keep original map entry for this BDF and leave
                // `pending_sync_hbm` active so the next cycle syncs to the newer lower rung.
                if let (Some(orig), Some(pending)) =
                    (initial_maps.get(param), pending_maps.get_mut(param))
                {
                    match orig.exact_value(bdf) {
                        Some(v) => {
                            let _ = pending.set_exact(bdf, v);
                        }
                        None => {
                            pending.remove_exact(bdf);
                        }
                    }
                }
                for (id, _, _, csh, _) in &mut cleared_markers {
                    if store.profiles.get(id).is_some_and(|p| p.last_bdf == *bdf) {
                        *csh = false;
                    }
                }
            }
        }
    }

    // 3. Commit only maps that actually changed (or have a pending sync/restore).
    for (param, map) in &pending_maps {
        let unchanged = initial_maps.get(param).is_some_and(|orig| orig == map);
        if unchanged && !force_write_params.contains(param) {
            continue;
        }
        backend
            .write_sysfs_map(param, map)
            .map_err(|e| e.io_error)?;
    }

    // Only clear pending recovery/sync/retirement markers AFTER ALL sysfs writes succeeded.
    for (id, old_bdf) in retired_targets_done {
        if let Some(prof) = store.profiles.get_mut(&id) {
            let before = prof.pending_retire_bdfs.len();
            prof.pending_retire_bdfs.retain(|b| b != &old_bdf);
            if prof.pending_retire_bdfs.len() != before {
                store_dirty = true;
            }
        }
    }
    for (id, ch, cg, csh, csg) in cleared_markers {
        if let Some(prof) = store.profiles.get_mut(&id) {
            if ch {
                prof.pending_restore_hbm = None;
                store_dirty = true;
            }
            if cg {
                prof.pending_restore_gpc = None;
                store_dirty = true;
            }
            if csh {
                prof.pending_sync_hbm = false;
                store_dirty = true;
            }
            if csg {
                prof.pending_sync_gpc = false;
                store_dirty = true;
            }
        }
    }

    Ok((applied, store_dirty))
}

/// Removes retired GPU BDF entries from live sysfs `*_ndiv_map` parameters (e.g. during `reset`),
/// skipping admin-locked entries and ignoring `NotFound` when `nvidia_rs` is not loaded.
pub fn clear_sysfs_entries_for_profiles<B: TuneBackend>(
    backend: &mut B,
    removed: &[(GpuFamily, String)],
) -> io::Result<()> {
    let overrides = backend.manual_overrides();
    for (family, bdf) in removed {
        if bdf.is_empty() {
            continue;
        }
        if let Some(hbm_param) = family.hbm_map_param() {
            if !overrides.is_locked(family.hbm_global_param(), Some(hbm_param), bdf) {
                match update_single_gpu_param(backend, hbm_param, bdf, RestoreTarget::Remove, false)
                {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
        if let Some(gpc_param) = family.gpc_map_param() {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), bdf) {
                match update_single_gpu_param(backend, gpc_param, bdf, RestoreTarget::Remove, false)
                {
                    Ok(()) => {}
                    Err(e) if e.kind() == io::ErrorKind::NotFound => {}
                    Err(e) => return Err(e),
                }
            }
        }
    }
    Ok(())
}

enum LadderResult {
    Completed,
    YieldedBusy,
    Unavailable,
    AbortedNonFault,
    Exhausted,
}

fn non_probing_status(st: ProfileStatus) -> ProfileStatus {
    if st == ProfileStatus::Probing {
        ProfileStatus::Unprofiled
    } else {
        st
    }
}

#[allow(clippy::too_many_arguments)]
fn restore_after_interrupt<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    gpu: &DiscoveredGpu,
    domain: ClockDomain,
    param: &str,
    prior_target: RestoreTarget,
    prev_status: ProfileStatus,
) -> io::Result<()> {
    let saved_status = non_probing_status(prev_status);
    match update_single_gpu_param(backend, param, &gpu.bdf, prior_target, true) {
        Ok(()) => {
            if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                prof.testing_domain = ClockDomain::None;
                prof.testing_ndiv = 0;
                match domain {
                    ClockDomain::Hbm => prof.pending_restore_hbm = None,
                    ClockDomain::Gpc => prof.pending_restore_gpc = None,
                    ClockDomain::None => {}
                }
                prof.status = saved_status;
                prof.updated_epoch = now_epoch();
            }
            save_if_enabled(store, state_path)?;
            Ok(())
        }
        Err(restore_err) => {
            // Do NOT clear recovery state or treat workload arrival as a stability fault:
            // record explicit pending restoration so startup/next tick retries the restore.
            if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                prof.testing_domain = ClockDomain::None;
                prof.testing_ndiv = 0;
                match domain {
                    ClockDomain::Hbm => prof.pending_restore_hbm = Some(prior_target),
                    ClockDomain::Gpc => prof.pending_restore_gpc = Some(prior_target),
                    ClockDomain::None => {}
                }
                prof.status = saved_status;
                prof.updated_epoch = now_epoch();
            }
            let _ = save_if_enabled(store, state_path);
            Err(restore_err)
        }
    }
}

/// Drains queued kmsg events before a probe step so pre-existing faults are processed by the live
/// ratchet instead of discarded, while leaving post-write settle faults intact for the probe.
/// If a fault demotion cannot be delivered to sysfs (or fails before save), preserves all
/// unprocessed events back on the backend queue and defers probing.
fn flush_kmsg_before_probe<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    filter_gpu: Option<&str>,
) -> io::Result<()> {
    let events = backend.drain_kmsg_events();
    let mut iter = events.into_iter();
    while let Some(ev) = iter.next() {
        match handle_fault_event_detailed(backend, store, state_path, &ev, filter_gpu) {
            Ok(FaultApplyOutcome::Applied | FaultApplyOutcome::Unchanged) => {}
            Ok(FaultApplyOutcome::DurablePendingSync(e)) => {
                // Already durably committed: do NOT requeue `ev`, only preserve remaining events.
                let remaining: Vec<FaultEvent> = iter.collect();
                if !remaining.is_empty() {
                    backend.requeue_kmsg_events(remaining);
                }
                return Err(e);
            }
            Err(e) => {
                // Failed before durable commit: preserve `ev` AND all remaining events.
                let mut remaining = Vec::with_capacity(1 + iter.len());
                remaining.push(ev);
                remaining.extend(iter);
                backend.requeue_kmsg_events(remaining);
                return Err(e);
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn probe_domain_ladder<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    gpu: &DiscoveredGpu,
    domain: ClockDomain,
    param: &str,
    ladder: &[u16],
    _pmu_volt: bool,
    multi_gv100: bool,
    filter_gpu: Option<&str>,
) -> io::Result<LadderResult> {
    // Drain pre-existing kmsg events BEFORE taking eligibility and restoration baselines so a
    // queued fault that demotes this GPU/domain governs both candidate selection and restore.
    flush_kmsg_before_probe(backend, store, state_path, filter_gpu)?;

    let mut prev_status = non_probing_status(
        store
            .profiles
            .get(&gpu.id)
            .map_or(ProfileStatus::Unprofiled, |p| p.status),
    );
    let mut prior_entry = backend.read_sysfs_map(param)?.exact_value(&gpu.bdf);
    let mut passed_rung: Option<(u16, f32)> = None;
    let mut failed_rung_active = false;

    for &ndiv in ladder {
        // Re-flush any newly queued faults before evaluating each rung, and refresh baseline if
        // a queued fault updated this GPU's profile/blacklist.
        let prev_demotions = store.profiles.get(&gpu.id).map_or(0, |p| p.demotions);
        flush_kmsg_before_probe(backend, store, state_path, filter_gpu)?;
        let cur_demotions = store.profiles.get(&gpu.id).map_or(0, |p| p.demotions);
        if cur_demotions != prev_demotions {
            prev_status = non_probing_status(
                store
                    .profiles
                    .get(&gpu.id)
                    .map_or(ProfileStatus::Unprofiled, |p| p.status),
            );
            prior_entry = backend.read_sysfs_map(param)?.exact_value(&gpu.bdf);
        }

        let allowed = store.profiles.get(&gpu.id).is_none_or(|p| match domain {
            ClockDomain::Hbm => p.is_hbm_allowed(ndiv),
            ClockDomain::Gpc => p.is_gpc_allowed(ndiv),
            ClockDomain::None => true,
        });
        if !allowed {
            continue;
        }
        // Ensure our restore target preserves explicit `Some(0)` while never re-applying a rung
        // that has since been blacklisted.
        let safe_prior = restore_target_from_opt(prior_entry.filter(|&v| {
            v == 0
                || store.profiles.get(&gpu.id).is_none_or(|p| match domain {
                    ClockDomain::Hbm => p.is_hbm_allowed(v),
                    ClockDomain::Gpc => p.is_gpc_allowed(v),
                    ClockDomain::None => true,
                })
        }));
        if backend.is_gpu_busy(gpu) {
            restore_after_interrupt(
                backend,
                store,
                state_path,
                gpu,
                domain,
                param,
                safe_prior,
                prev_status,
            )?;
            return Ok(LadderResult::YieldedBusy);
        }

        // Persist crash breadcrumb BEFORE applying the candidate clock rung.
        if let Some(prof) = store.profiles.get_mut(&gpu.id) {
            prof.status = ProfileStatus::Probing;
            prof.testing_domain = domain;
            prof.testing_ndiv = ndiv;
            prof.updated_epoch = now_epoch();
        }
        save_if_enabled(store, state_path)?;

        if let Err(write_err) = update_single_gpu_param_classified(
            backend,
            param,
            &gpu.bdf,
            RestoreTarget::Set(ndiv),
            true,
        ) {
            if write_err.confirmed_not_applied {
                // Candidate never reached the driver: clear breadcrumb so recovery does not
                // falsely blacklist this untested rung. If an earlier rung ALREADY failed and
                // remains in the live map, keep `pending_restore_*` set so reconciliation replaces it.
                if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                    prof.testing_domain = ClockDomain::None;
                    prof.testing_ndiv = 0;
                    prof.status = prev_status;
                    if failed_rung_active {
                        match domain {
                            ClockDomain::Hbm => prof.pending_restore_hbm = Some(safe_prior),
                            ClockDomain::Gpc => prof.pending_restore_gpc = Some(safe_prior),
                            ClockDomain::None => {}
                        }
                    }
                    prof.updated_epoch = now_epoch();
                }
                let _ = save_if_enabled(store, state_path);
            }
            return Err(write_err.io_error);
        }
        // New rung reached sysfs; clear any prior failed-rung pending restore while testing it.
        if failed_rung_active {
            if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                match domain {
                    ClockDomain::Hbm => prof.pending_restore_hbm = None,
                    ClockDomain::Gpc => prof.pending_restore_gpc = None,
                    ClockDomain::None => {}
                }
            }
        }

        backend.settle_clock_change(gpu, domain, ndiv);

        let outcome = match domain {
            ClockDomain::Hbm => backend.probe_hbm(gpu, ndiv, multi_gv100),
            ClockDomain::Gpc => backend.probe_gpc(gpu, ndiv, multi_gv100),
            ClockDomain::None => ProbeOutcome::Unavailable,
        };
        match outcome {
            ProbeOutcome::Passed { metric } => {
                passed_rung = Some((ndiv, metric));
                if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                    prof.testing_domain = ClockDomain::None;
                    prof.testing_ndiv = 0;
                    prof.status = prev_status;
                    match domain {
                        ClockDomain::Hbm => {
                            prof.hbm_ndiv = ndiv;
                            prof.hbm_bw_gbps = metric;
                            prof.pending_restore_hbm = None;
                        }
                        ClockDomain::Gpc => {
                            prof.gpc_ndiv = ndiv;
                            prof.sm_gflops = metric;
                            prof.pending_restore_gpc = None;
                        }
                        ClockDomain::None => {}
                    }
                    prof.updated_epoch = now_epoch();
                }
                save_if_enabled(store, state_path)?;
                break;
            }
            ProbeOutcome::Failed { reason } => {
                let mhz = match domain {
                    ClockDomain::Hbm => gpu.family.hbm_ndiv_to_mhz(ndiv),
                    ClockDomain::Gpc => gpu.family.gpc_ndiv_to_mhz(ndiv),
                    ClockDomain::None => 0.0,
                };
                eprintln!(
                    "nvdriver-tune: {} {} NDIV {} ({:.1} MHz) failed: {reason}",
                    gpu.bdf,
                    domain.as_str().to_ascii_uppercase(),
                    ndiv,
                    mhz
                );
                failed_rung_active = true;
                if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                    prof.testing_domain = ClockDomain::None;
                    prof.testing_ndiv = 0;
                    prof.status = prev_status;
                    // Never store an unpassed lower rung as a validated ceiling, AND keep a
                    // pending recovery target recorded until the failed rung is replaced in sysfs.
                    match domain {
                        ClockDomain::Hbm => {
                            prof.record_bad_hbm(ndiv);
                            if prof.hbm_ndiv != 0 && !prof.is_hbm_allowed(prof.hbm_ndiv) {
                                prof.hbm_ndiv = 0;
                            }
                            let fallback = restore_target_from_opt(
                                prior_entry.filter(|&v| v == 0 || prof.is_hbm_allowed(v)),
                            );
                            prof.pending_restore_hbm = Some(fallback);
                        }
                        ClockDomain::Gpc => {
                            prof.record_bad_gpc(ndiv);
                            if prof.gpc_ndiv != 0 && !prof.is_gpc_allowed(prof.gpc_ndiv) {
                                prof.gpc_ndiv = 0;
                            }
                            let fallback = restore_target_from_opt(
                                prior_entry.filter(|&v| v == 0 || prof.is_gpc_allowed(v)),
                            );
                            prof.pending_restore_gpc = Some(fallback);
                        }
                        ClockDomain::None => {}
                    }
                    prof.updated_epoch = now_epoch();
                }
                save_if_enabled(store, state_path)?;
            }
            other => {
                let result = match other {
                    ProbeOutcome::YieldedBusy => LadderResult::YieldedBusy,
                    ProbeOutcome::Unavailable => LadderResult::Unavailable,
                    ProbeOutcome::SetupError { reason } => {
                        eprintln!(
                            "nvdriver-tune: {} {} probe setup failed (not blacklisting NDIV {}): {reason}",
                            gpu.bdf,
                            domain.as_str().to_ascii_uppercase(),
                            ndiv,
                        );
                        LadderResult::AbortedNonFault
                    }
                    ProbeOutcome::ClockNotApplied {
                        requested_mhz,
                        observed_mhz,
                    } => {
                        eprintln!(
                            "nvdriver-tune: {} {} requested NDIV {} ({:.1} MHz) was not confirmed on hwmon (observed {:?} MHz); not certifying",
                            gpu.bdf,
                            domain.as_str().to_ascii_uppercase(),
                            ndiv,
                            requested_mhz,
                            observed_mhz,
                        );
                        LadderResult::AbortedNonFault
                    }
                    ProbeOutcome::TimedOut { reason } => {
                        eprintln!(
                            "nvdriver-tune: {} {} NDIV {} timed out: {reason}",
                            gpu.bdf,
                            domain.as_str().to_ascii_uppercase(),
                            ndiv,
                        );
                        LadderResult::AbortedNonFault
                    }
                    ProbeOutcome::Passed { .. } | ProbeOutcome::Failed { .. } => unreachable!(),
                };
                restore_after_interrupt(
                    backend,
                    store,
                    state_path,
                    gpu,
                    domain,
                    param,
                    safe_prior,
                    prev_status,
                )?;
                return Ok(result);
            }
        }
    }

    if let Some((chosen, chosen_metric)) = passed_rung {
        update_single_gpu_param(backend, param, &gpu.bdf, RestoreTarget::Set(chosen), false)?;
        if let Some(prof) = store.profiles.get_mut(&gpu.id) {
            match domain {
                ClockDomain::Hbm => {
                    prof.hbm_ndiv = chosen;
                    prof.pending_restore_hbm = None;
                    if chosen_metric > 0.0 {
                        prof.hbm_bw_gbps = chosen_metric;
                    }
                }
                ClockDomain::Gpc => {
                    prof.gpc_ndiv = chosen;
                    prof.pending_restore_gpc = None;
                    if chosen_metric > 0.0 {
                        prof.sm_gflops = chosen_metric;
                    }
                }
                ClockDomain::None => {}
            }
        }
        return Ok(LadderResult::Completed);
    }

    // No rung passed (ladder exhausted or all rungs blacklisted): revert per-BDF override to
    // driver default and mark profile `Failed` rather than `Calibrated`.
    let revert_res =
        update_single_gpu_param(backend, param, &gpu.bdf, RestoreTarget::Remove, false);
    if let Some(prof) = store.profiles.get_mut(&gpu.id) {
        prof.testing_domain = ClockDomain::None;
        prof.testing_ndiv = 0;
        prof.status = ProfileStatus::Failed;
        match domain {
            ClockDomain::Hbm => {
                prof.hbm_ndiv = 0;
                prof.pending_restore_hbm = revert_res.is_err().then_some(RestoreTarget::Remove);
            }
            ClockDomain::Gpc => {
                prof.gpc_ndiv = 0;
                prof.pending_restore_gpc = revert_res.is_err().then_some(RestoreTarget::Remove);
            }
            ClockDomain::None => {}
        }
        prof.updated_epoch = now_epoch();
    }
    save_if_enabled(store, state_path)?;
    revert_res?;
    Ok(LadderResult::Exhausted)
}

/// Restores a GPC isolation setting applied before Stage 1 (HBM) if Stage 1 exits early,
/// honoring any newer GPC-specific demotion that occurred while Stage 1 drained queued faults
/// (while preserving `orig_gpc_entry`, including `Set(0)`, after an HBM-only demotion).
#[allow(clippy::too_many_arguments)]
fn restore_gpc_isolation<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    gpu: &DiscoveredGpu,
    gpc_param: &str,
    orig_gpc_entry: Option<u16>,
    gpc_state_before: (u16, u16),
) -> io::Result<()> {
    let (gpc_ndiv_before, gpc_min_bad_before) = gpc_state_before;
    let target = match store.profiles.get(&gpu.id) {
        Some(prof)
            if prof.gpc_ndiv != gpc_ndiv_before
                || prof.gpc_min_bad_ndiv != gpc_min_bad_before
                || orig_gpc_entry.is_some_and(|v| v != 0 && !prof.is_gpc_allowed(v)) =>
        {
            if prof.gpc_ndiv > 0 {
                RestoreTarget::Set(prof.gpc_ndiv)
            } else {
                RestoreTarget::Remove
            }
        }
        _ => restore_target_from_opt(orig_gpc_entry),
    };
    if let Err(err) = update_single_gpu_param(backend, gpc_param, &gpu.bdf, target, true) {
        if let Some(prof) = store.profiles.get_mut(&gpu.id) {
            prof.pending_restore_gpc = Some(target);
            prof.updated_epoch = now_epoch();
        }
        let _ = save_if_enabled(store, state_path);
        return Err(err);
    }
    Ok(())
}

/// Calibrates unprofiled (or `force`d) idle GPUs one by one, persisting crash breadcrumbs before
/// each probe step and yielding immediately if a user opens a GPU mid-probe.
pub fn calibrate_gpus<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    filter_gpu: Option<&str>,
    force: bool,
) -> io::Result<RunReport> {
    let mut report = reconcile_and_apply_filtered(backend, store, state_path, filter_gpu)?;
    let gpus = backend.discover_gpus();
    let overrides = backend.manual_overrides();
    let pmu_volt = backend.v100_pmu_volt_enabled();
    let multi_gv100 = gpus.iter().filter(|g| g.family == GpuFamily::Gv100).count() > 1;

    for gpu in &gpus {
        if !matches_gpu_filter(gpu, filter_gpu) {
            continue;
        }
        // Only calibrate GPUs with hardware-bound identity (DSN/UUID) and live-applied clock
        // controls + readback (currently GV100). GP100, GA100, Other, and BDF-only devices remain
        // inventory-only so untested or slot-swapped ceilings are never saved.
        if !gpu.has_stable_identity() || !gpu.family.supports_live_calibration() {
            continue;
        }
        let needs_cal = store
            .profiles
            .get(&gpu.id)
            .is_none_or(|p| force || p.status == ProfileStatus::Unprofiled);
        if !needs_cal {
            continue;
        }
        if backend.is_gpu_busy(gpu) {
            report.skipped_busy += 1;
            continue;
        }

        // If `force`, clear previous blacklists so the user explicitly re-tests the full ladder.
        if force {
            if let Some(prof) = store.profiles.get_mut(&gpu.id) {
                prof.hbm_min_bad_ndiv = 0;
                prof.gpc_min_bad_ndiv = 0;
            }
        }

        // Hold GPC at safe baseline while probing HBM so memory and core stability stay isolated.
        // Record the original GPC entry & GPC-specific profile state so any early HBM exit restores safely.
        let mut isolated_gpc: Option<(&'static str, Option<u16>, (u16, u16))> = None;
        if let Some(gpc_param) = gpu.family.gpc_map_param() {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                let orig_gpc = backend.read_sysfs_map(gpc_param)?.exact_value(&gpu.bdf);
                let gpc_state_before = store
                    .profiles
                    .get(&gpu.id)
                    .map_or((0, 0), |p| (p.gpc_ndiv, p.gpc_min_bad_ndiv));
                update_single_gpu_param(
                    backend,
                    gpc_param,
                    &gpu.bdf,
                    RestoreTarget::Set(gpu.family.safe_gpc_ndiv()),
                    true,
                )?;
                isolated_gpc = Some((gpc_param, orig_gpc, gpc_state_before));
            }
        }

        // --- Stage 1: HBM ladder ---
        if let Some(hbm_param) = gpu.family.hbm_map_param() {
            if !overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                let stage1 = probe_domain_ladder(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Hbm,
                    hbm_param,
                    gpu.family.hbm_ladder(),
                    pmu_volt,
                    multi_gv100,
                    filter_gpu,
                );
                let result = match stage1 {
                    Ok(r) => r,
                    Err(e) => {
                        if let Some((gpc_param, orig_gpc, dem_before)) = isolated_gpc {
                            let _ = restore_gpc_isolation(
                                backend, store, state_path, gpu, gpc_param, orig_gpc, dem_before,
                            );
                        }
                        return Err(e);
                    }
                };
                match result {
                    LadderResult::Completed => {}
                    other => {
                        if let Some((gpc_param, orig_gpc, dem_before)) = isolated_gpc {
                            restore_gpc_isolation(
                                backend, store, state_path, gpu, gpc_param, orig_gpc, dem_before,
                            )?;
                        }
                        if matches!(other, LadderResult::YieldedBusy) {
                            report.skipped_busy += 1;
                        }
                        continue;
                    }
                }
            }
        }

        // --- Stage 2: P0 GPC / SM LRF ladder ---
        if let Some(gpc_param) = gpu.family.gpc_map_param() {
            if !overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                // Restore original GPC entry before starting Stage 2 so `probe_domain_ladder`
                // sees the pre-calibration GPC entry as its restore target if Stage 2 yields.
                if let Some((param, orig_gpc, dem_before)) = isolated_gpc {
                    restore_gpc_isolation(
                        backend, store, state_path, gpu, param, orig_gpc, dem_before,
                    )?;
                }
                match probe_domain_ladder(
                    backend,
                    store,
                    state_path,
                    gpu,
                    ClockDomain::Gpc,
                    gpc_param,
                    gpu.family.gpc_ladder(pmu_volt),
                    pmu_volt,
                    multi_gv100,
                    filter_gpu,
                )? {
                    LadderResult::Completed => {}
                    LadderResult::YieldedBusy => {
                        report.skipped_busy += 1;
                        continue;
                    }
                    LadderResult::Unavailable
                    | LadderResult::AbortedNonFault
                    | LadderResult::Exhausted => continue,
                }
            }
        }

        if let Some(prof) = store.profiles.get_mut(&gpu.id) {
            prof.status = ProfileStatus::Calibrated;
            prof.testing_domain = ClockDomain::None;
            prof.testing_ndiv = 0;
            prof.updated_epoch = now_epoch();
            eprintln!(
                "nvdriver-tune: calibrated {} ({}) -> HBM NDIV {} ({:.1} MHz, {:.1} GB/s), GPC NDIV {} ({:.1} MHz, {:.1} GFLOPS)",
                gpu.bdf,
                gpu.id,
                prof.hbm_ndiv,
                gpu.family.hbm_ndiv_to_mhz(prof.hbm_ndiv),
                prof.hbm_bw_gbps,
                prof.gpc_ndiv,
                gpu.family.gpc_ndiv_to_mhz(prof.gpc_ndiv),
                prof.sm_gflops,
            );
        }
        save_if_enabled(store, state_path)?;
        report.calibrated_gpus += 1;
    }

    Ok(report)
}

/// Resolves the target GPU for a [`FaultEvent`] using explicit identity (`bdf` or `gpu_id`),
/// falling back to a sole GV100 only for unattributed GV100 HBM events on single-GV100 hosts.
fn resolve_fault_gpu<'a>(
    gpus: &'a [DiscoveredGpu],
    event: &FaultEvent,
) -> Option<&'a DiscoveredGpu> {
    if let Some(ref bdf) = event.bdf {
        return gpus.iter().find(|g| &g.bdf == bdf);
    }
    if let Some(gid) = event.gpu_id {
        let mut matches = gpus
            .iter()
            .filter(|g| pci_gpu_id_of_bdf(&g.bdf) == Some(gid));
        let first = matches.next()?;
        if matches.next().is_some() {
            return None;
        }
        return Some(first);
    }
    match event.kind {
        FaultKind::HbmAdaptiveBackoff { .. } | FaultKind::HbmLockFailed { .. } => {
            let gv100s: Vec<&DiscoveredGpu> = gpus
                .iter()
                .filter(|g| g.family == GpuFamily::Gv100)
                .collect();
            if gv100s.len() == 1 {
                Some(gv100s[0])
            } else {
                if gv100s.len() > 1 {
                    eprintln!(
                        "nvdriver-tune: ignoring unattributed GV100 HBM fault on multi-GPU host ({} GV100s); event lacked PCI BDF",
                        gv100s.len()
                    );
                }
                None
            }
        }
        FaultKind::SmFault { .. } | FaultKind::HbmEccXid { .. } => None,
    }
}

/// Outcome of applying a live fault event, separating a pre-commit save error from a post-commit
/// sysfs delivery failure so the watcher retries synchronization instead of double-demoting.
#[derive(Debug)]
pub enum FaultApplyOutcome {
    Unchanged,
    Applied,
    /// Demotion was durably saved with `pending_sync_* = true`, but live sysfs application failed.
    /// Retry `reconcile_and_apply` rather than replaying the `FaultEvent`.
    DurablePendingSync(io::Error),
}

/// Persists a fault demotion to `profiles.conf` BEFORE writing sysfs so a failed sysfs write or
/// restart can never lose the demotion or replay the old higher ceiling.
#[allow(clippy::too_many_arguments)]
fn persist_and_apply_demotion<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    gpu_id: &str,
    domain: ClockDomain,
    param: &str,
    bdf: &str,
    next_ndiv: u16,
) -> io::Result<FaultApplyOutcome> {
    if let Some(prof) = store.profiles.get_mut(gpu_id) {
        match domain {
            ClockDomain::Hbm => prof.pending_sync_hbm = true,
            ClockDomain::Gpc => prof.pending_sync_gpc = true,
            ClockDomain::None => {}
        }
    }
    // Distinguish pre-rename failures (safe to retry the fault event) from post-rename directory
    // sync failures (the new demoted profile is ALREADY visible on disk, so do not replay the event).
    if let Err(save_err) = save_if_enabled_classified(store, state_path) {
        if save_err.committed_rename {
            return Ok(FaultApplyOutcome::DurablePendingSync(save_err.io_error));
        }
        return Err(save_err.io_error);
    }
    // Once saved durably, a sysfs failure returns `DurablePendingSync` so the watcher retries
    // sysfs synchronization of this target instead of re-interpreting the event a second time.
    let target = if next_ndiv > 0 {
        RestoreTarget::Set(next_ndiv)
    } else {
        RestoreTarget::Remove
    };
    if let Err(e) = update_single_gpu_param(backend, param, bdf, target, false) {
        return Ok(FaultApplyOutcome::DurablePendingSync(e));
    }
    if let Some(prof) = store.profiles.get_mut(gpu_id) {
        match domain {
            ClockDomain::Hbm => {
                prof.pending_sync_hbm = false;
                if next_ndiv == 0 {
                    prof.pending_restore_hbm = None;
                }
            }
            ClockDomain::Gpc => {
                prof.pending_sync_gpc = false;
                if next_ndiv == 0 {
                    prof.pending_restore_gpc = None;
                }
            }
            ClockDomain::None => {}
        }
    }
    let _ = save_if_enabled(store, state_path);
    Ok(FaultApplyOutcome::Applied)
}

/// Processes a single live `/dev/kmsg` fault event, returning [`FaultApplyOutcome`] so callers can
/// distinguish pre-commit errors from post-commit sysfs delivery failures.
pub fn handle_fault_event_detailed<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    event: &FaultEvent,
    filter_gpu: Option<&str>,
) -> io::Result<FaultApplyOutcome> {
    handle_fault_event_detailed_bound(backend, store, state_path, event, filter_gpu, None)
}

/// Same as [`handle_fault_event_detailed`], but when `expected_gpu_id` is `Some(id)`, binds the
/// fault strictly to that hardware ID in a single discovery snapshot (so a moved card still
/// receives its demotion and a replacement card in the old slot can never receive it).
fn handle_fault_event_detailed_bound<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    event: &FaultEvent,
    filter_gpu: Option<&str>,
    expected_gpu_id: Option<&str>,
) -> io::Result<FaultApplyOutcome> {
    let gpus = backend.discover_gpus();
    let gpu = match expected_gpu_id {
        Some(id) => gpus.iter().find(|g| g.id == id),
        None => resolve_fault_gpu(&gpus, event),
    };
    let Some(gpu) = gpu else {
        return Ok(FaultApplyOutcome::Unchanged);
    };
    if !matches_gpu_filter(gpu, filter_gpu)
        || !gpu.has_stable_identity()
        || !gpu.family.supports_live_calibration()
    {
        return Ok(FaultApplyOutcome::Unchanged);
    }
    let overrides = backend.manual_overrides();
    let pmu_volt = backend.v100_pmu_volt_enabled();

    match event.kind {
        FaultKind::SmFault { xid } => {
            let Some(gpc_param) = gpu.family.gpc_map_param() else {
                return Ok(FaultApplyOutcome::Unchanged);
            };
            if overrides.is_locked(Some("v100_p0_gpc_ndiv"), Some(gpc_param), &gpu.bdf) {
                return Ok(FaultApplyOutcome::Unchanged);
            }
            let next_opt = {
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                prof.demote_gpc(pmu_volt)
            };
            if let Some(next) = next_opt {
                eprintln!(
                    "nvdriver-tune: live Xid {xid} on {} -> demoting GPC NDIV to {next} ({:.1} MHz)",
                    gpu.bdf,
                    gpu.family.gpc_ndiv_to_mhz(next)
                );
                return persist_and_apply_demotion(
                    backend,
                    store,
                    state_path,
                    &gpu.id,
                    ClockDomain::Gpc,
                    gpc_param,
                    &gpu.bdf,
                    next,
                );
            }
        }
        FaultKind::HbmEccXid { xid } => {
            let Some(hbm_param) = gpu.family.hbm_map_param() else {
                return Ok(FaultApplyOutcome::Unchanged);
            };
            if overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                return Ok(FaultApplyOutcome::Unchanged);
            }
            let next_opt = {
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                prof.demote_hbm(None, None)
            };
            if let Some(next) = next_opt {
                eprintln!(
                    "nvdriver-tune: live HBM Xid {xid} on {} -> demoting HBM NDIV to {next} ({:.1} MHz)",
                    gpu.bdf,
                    gpu.family.hbm_ndiv_to_mhz(next)
                );
                return persist_and_apply_demotion(
                    backend,
                    store,
                    state_path,
                    &gpu.id,
                    ClockDomain::Hbm,
                    hbm_param,
                    &gpu.bdf,
                    next,
                );
            }
        }
        FaultKind::HbmAdaptiveBackoff { from_ndiv, to_ndiv } => {
            let Some(hbm_param) = gpu.family.hbm_map_param() else {
                return Ok(FaultApplyOutcome::Unchanged);
            };
            if overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                return Ok(FaultApplyOutcome::Unchanged);
            }
            let next_opt = {
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                if prof.hbm_ndiv == from_ndiv || prof.hbm_ndiv == 0 || prof.hbm_ndiv > to_ndiv {
                    prof.demote_hbm(Some(from_ndiv), Some(to_ndiv))
                } else {
                    None
                }
            };
            if let Some(next) = next_opt {
                eprintln!(
                    "nvdriver-tune: persisting kernel HBM backoff on {} ({from_ndiv} -> {next})",
                    gpu.bdf
                );
                return persist_and_apply_demotion(
                    backend,
                    store,
                    state_path,
                    &gpu.id,
                    ClockDomain::Hbm,
                    hbm_param,
                    &gpu.bdf,
                    next,
                );
            }
        }
        FaultKind::HbmLockFailed { ndiv } => {
            let Some(hbm_param) = gpu.family.hbm_map_param() else {
                return Ok(FaultApplyOutcome::Unchanged);
            };
            if overrides.is_locked(gpu.family.hbm_global_param(), Some(hbm_param), &gpu.bdf) {
                return Ok(FaultApplyOutcome::Unchanged);
            }
            let next_opt = {
                let prof = store
                    .profiles
                    .entry(gpu.id.clone())
                    .or_insert_with(|| GpuProfile::new_for_gpu(gpu));
                if prof.hbm_ndiv == ndiv || prof.hbm_ndiv == 0 {
                    prof.demote_hbm(Some(ndiv), None)
                } else {
                    None
                }
            };
            if let Some(next) = next_opt {
                return persist_and_apply_demotion(
                    backend,
                    store,
                    state_path,
                    &gpu.id,
                    ClockDomain::Hbm,
                    hbm_param,
                    &gpu.bdf,
                    next,
                );
            }
        }
    }

    Ok(FaultApplyOutcome::Unchanged)
}

/// Processes a single live `/dev/kmsg` fault event, persisting the demotion durably first and
/// then stepping down the affected GPU's ceiling live via sysfs.
pub fn handle_fault_event<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    state_path: Option<&Path>,
    event: &FaultEvent,
    filter_gpu: Option<&str>,
) -> io::Result<bool> {
    match handle_fault_event_detailed(backend, store, state_path, event, filter_gpu)? {
        FaultApplyOutcome::Unchanged => Ok(false),
        FaultApplyOutcome::Applied => Ok(true),
        FaultApplyOutcome::DurablePendingSync(e) => Err(e),
    }
}

/// Queued fault bound to the stable hardware identity observed at drain time, so a deferred
/// retry follows that physical card even if it moves and can never demote a replacement occupant.
struct BoundFaultEvent {
    gpu_id: String,
    event: FaultEvent,
}

fn process_retry_events<B: TuneBackend>(
    backend: &mut B,
    store: &mut ProfileStore,
    persist_path: Option<&Path>,
    retry_events: &mut VecDeque<BoundFaultEvent>,
    needs_sysfs_resync: &mut bool,
    filter_gpu: Option<&str>,
) {
    if *needs_sysfs_resync {
        match reconcile_and_apply_filtered(backend, store, persist_path, filter_gpu) {
            Ok(_) => *needs_sysfs_resync = false,
            Err(e) => {
                eprintln!("nvdriver-tune: pending sysfs synchronization failed (retrying): {e}");
                return;
            }
        }
    }
    while let Some(item) = retry_events.pop_front() {
        match handle_fault_event_detailed_bound(
            backend,
            store,
            persist_path,
            &item.event,
            filter_gpu,
            Some(&item.gpu_id),
        ) {
            Ok(FaultApplyOutcome::Applied | FaultApplyOutcome::Unchanged) => {}
            Ok(FaultApplyOutcome::DurablePendingSync(e)) => {
                // Demotion is already durably saved with `pending_sync_* = true`:
                // do NOT requeue `item` (which would double-demote), schedule sysfs resync instead!
                eprintln!(
                    "nvdriver-tune: demotion persisted; live sysfs write failed (will retry sync): {e}"
                );
                *needs_sysfs_resync = true;
                break;
            }
            Err(e) => {
                eprintln!("nvdriver-tune: fault demotion failed before save (retrying): {e}");
                retry_events.push_front(item);
                break;
            }
        }
    }
}

pub fn run_watch_loop(
    state_path: &Path,
    dry_run: bool,
    filter_gpu: Option<&str>,
) -> io::Result<()> {
    let mut backend = LinuxBackend::new(dry_run);
    if !dry_run {
        backend.ensure_kmsg()?;
    }

    let mut dry_store = if dry_run {
        Some(ProfileStore::load(state_path)?)
    } else {
        None
    };

    let mut last_cal_attempt = Instant::now() - Duration::from_secs(600);
    let cal_interval = Duration::from_secs(30);
    let mut retry_events: VecDeque<BoundFaultEvent> = VecDeque::new();
    let mut needs_sysfs_resync = false;

    loop {
        if last_cal_attempt.elapsed() >= cal_interval {
            if let Some(store) = dry_store.as_mut() {
                let _ = calibrate_gpus(&mut backend, store, None, filter_gpu, false)?;
            } else {
                let _lock = StateLock::acquire(state_path)?;
                let mut store = ProfileStore::load(state_path)?;
                let _ = calibrate_gpus(
                    &mut backend,
                    &mut store,
                    Some(state_path),
                    filter_gpu,
                    false,
                )?;
            }
            needs_sysfs_resync = false;
            last_cal_attempt = Instant::now();
        }

        let drained = backend.drain_kmsg_events();
        if !drained.is_empty() {
            let gpus = backend.discover_gpus();
            for event in drained {
                // Only enqueue events that resolve to a stable hardware identity at drain time;
                // never defer unbound/unattributed events that could later match a new occupant.
                if let Some(gpu) = resolve_fault_gpu(&gpus, &event) {
                    if gpu.has_stable_identity()
                        && gpu.family.supports_live_calibration()
                        && matches_gpu_filter(gpu, filter_gpu)
                    {
                        retry_events.push_back(BoundFaultEvent {
                            gpu_id: gpu.id.clone(),
                            event,
                        });
                    }
                }
            }
        }
        if !retry_events.is_empty() || needs_sysfs_resync {
            if let Some(store) = dry_store.as_mut() {
                process_retry_events(
                    &mut backend,
                    store,
                    None,
                    &mut retry_events,
                    &mut needs_sysfs_resync,
                    filter_gpu,
                );
            } else {
                let _lock = StateLock::acquire(state_path)?;
                let mut store = ProfileStore::load(state_path)?;
                process_retry_events(
                    &mut backend,
                    &mut store,
                    Some(state_path),
                    &mut retry_events,
                    &mut needs_sysfs_resync,
                    filter_gpu,
                );
            }
        }

        thread::sleep(Duration::from_secs(1));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBackend {
        gpus: Vec<DiscoveredGpu>,
        overrides: ManualOverrides,
        pmu_volt: bool,
        busy_bdfs: Vec<String>,
        maps: BTreeMap<String, BdfClockMap>,
        hwmon: BTreeMap<String, HwmonSample>,
        /// Max passing HBM NDIV per BDF (anything strictly above fails).
        max_good_hbm: BTreeMap<String, u16>,
        /// Max passing GPC NDIV per BDF (anything strictly above fails).
        max_good_gpc: BTreeMap<String, u16>,
        /// If true, next `probe_hbm` yields busy.
        yield_on_hbm: bool,
        /// Optional forced HBM probe outcome override.
        forced_hbm_outcome: Option<ProbeOutcome>,
        /// Optional forced write failure on next `write_sysfs_map` for a param.
        fail_next_write: Option<(String, bool)>,
        /// Optional forced read failure on `read_sysfs_map` for a param.
        fail_read_param: Option<String>,
        /// Number of actual `write_sysfs_map` calls per parameter.
        write_counts: BTreeMap<String, usize>,
        kmsg: Vec<FaultEvent>,
    }

    impl MockBackend {
        fn with_v100(bdf: &str, dsn: u64, max_hbm: u16, max_gpc: u16) -> Self {
            let mut max_good_hbm = BTreeMap::new();
            max_good_hbm.insert(bdf.to_string(), max_hbm);
            let mut max_good_gpc = BTreeMap::new();
            max_good_gpc.insert(bdf.to_string(), max_gpc);
            Self {
                gpus: vec![DiscoveredGpu {
                    bdf: bdf.to_string(),
                    id: format!("dsn:{dsn:016x}"),
                    dsn: Some(dsn),
                    uuid: None,
                    minor: Some(0),
                    pci_device: 0x1db5,
                    family: GpuFamily::Gv100,
                }],
                overrides: ManualOverrides::default(),
                pmu_volt: true,
                busy_bdfs: Vec::new(),
                maps: BTreeMap::new(),
                hwmon: BTreeMap::new(),
                max_good_hbm,
                max_good_gpc,
                yield_on_hbm: false,
                forced_hbm_outcome: None,
                fail_next_write: None,
                fail_read_param: None,
                write_counts: BTreeMap::new(),
                kmsg: Vec::new(),
            }
        }
    }

    impl TuneBackend for MockBackend {
        fn discover_gpus(&self) -> Vec<DiscoveredGpu> {
            self.gpus.clone()
        }
        fn manual_overrides(&self) -> ManualOverrides {
            self.overrides.clone()
        }
        fn v100_pmu_volt_enabled(&self) -> bool {
            self.pmu_volt
        }
        fn read_hwmon(&self, bdf: &str) -> HwmonSample {
            self.hwmon.get(bdf).copied().unwrap_or_default()
        }
        fn is_gpu_busy(&self, gpu: &DiscoveredGpu) -> bool {
            self.busy_bdfs.iter().any(|b| b == &gpu.bdf)
        }
        fn read_sysfs_map(&self, param: &str) -> io::Result<BdfClockMap> {
            if self.fail_read_param.as_deref() == Some(param) {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "simulated read error",
                ));
            }
            Ok(self.maps.get(param).cloned().unwrap_or_default())
        }
        fn write_sysfs_map(
            &mut self,
            param: &str,
            entries: &BdfClockMap,
        ) -> Result<(), SysfsWriteError> {
            entries
                .format_checked()
                .map_err(SysfsWriteError::rejected)?;
            if let Some((ref target, confirmed)) = self.fail_next_write.clone() {
                if target == param {
                    self.fail_next_write = None;
                    let err = io::Error::other("simulated write error");
                    return Err(if confirmed {
                        SysfsWriteError::rejected(err)
                    } else {
                        SysfsWriteError::uncertain(err)
                    });
                }
            }
            *self.write_counts.entry(param.to_string()).or_insert(0) += 1;
            self.maps.insert(param.to_string(), entries.clone());
            Ok(())
        }
        fn drain_kmsg_events(&mut self) -> Vec<FaultEvent> {
            std::mem::take(&mut self.kmsg)
        }
        fn requeue_kmsg_events(&mut self, mut events: Vec<FaultEvent>) {
            events.append(&mut self.kmsg);
            self.kmsg = events;
        }
        fn settle_clock_change(&mut self, _gpu: &DiscoveredGpu, _domain: ClockDomain, _ndiv: u16) {}
        fn probe_hbm(
            &mut self,
            gpu: &DiscoveredGpu,
            ndiv: u16,
            _multi_gv100: bool,
        ) -> ProbeOutcome {
            if let Some(ref forced) = self.forced_hbm_outcome {
                return forced.clone();
            }
            if self.yield_on_hbm {
                return ProbeOutcome::YieldedBusy;
            }
            let ceiling = self.max_good_hbm.get(&gpu.bdf).copied().unwrap_or(65);
            if ndiv <= ceiling {
                ProbeOutcome::Passed {
                    metric: f32::from(ndiv) * 11.5,
                }
            } else {
                ProbeOutcome::Failed {
                    reason: format!("ECC delta at NDIV {ndiv}"),
                }
            }
        }
        fn probe_gpc(
            &mut self,
            gpu: &DiscoveredGpu,
            ndiv: u16,
            _multi_gv100: bool,
        ) -> ProbeOutcome {
            let ceiling = self.max_good_gpc.get(&gpu.bdf).copied().unwrap_or(172);
            if ndiv <= ceiling {
                ProbeOutcome::Passed {
                    metric: f32::from(ndiv) * 75.0,
                }
            } else {
                ProbeOutcome::Failed {
                    reason: format!("SM LRF Xid 48 at NDIV {ndiv}"),
                }
            }
        }
    }

    #[test]
    fn marginal_v100_bins_down_to_stock_hbm_and_1290_core() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0xdead_beef_0001, 65, 172);
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 1);

        let prof = store.profiles.get("dsn:0000deadbeef0001").unwrap();
        assert_eq!(prof.status, ProfileStatus::Calibrated);
        assert_eq!(prof.hbm_ndiv, 65);
        assert_eq!(prof.hbm_min_bad_ndiv, 67);
        assert_eq!(prof.gpc_ndiv, 172);
        assert_eq!(prof.gpc_min_bad_ndiv, 180);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(65)
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(172)
        );
    }

    #[test]
    fn golden_v100_follows_slot_move_and_retires_old_bdf_map_entry() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0xaaaa_bbbb_0002, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        let prof = store.profiles.get("dsn:0000aaaabbbb0002").unwrap();
        assert_eq!(prof.hbm_ndiv, 82);
        assert_eq!(prof.gpc_ndiv, 190);

        // Move the physical GPU to a different PCIe slot while module remains loaded:
        // old BDF entry MUST be retired so a successor card in 81:00.0 never inherits 82/190!
        backend.gpus[0].bdf = "0000:b3:00.0".into();
        let rep = reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(rep.applied_gpus, 1);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            None
        );
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:b3:00.0")),
            Some(82)
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            None
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:b3:00.0")),
            Some(190)
        );
    }

    #[test]
    fn yield_on_user_open_restores_gpc_isolation_and_does_not_blacklist() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1111_2222_3333, 82, 190);
        // Simulate forced recalibration of a card already running GPC 190.
        let mut gpc_map = BdfClockMap::default();
        gpc_map.set_exact("0000:81:00.0", 190).unwrap();
        backend.maps.insert("v100_p0_gpc_ndiv_map".into(), gpc_map);
        backend.yield_on_hbm = true;

        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);
        assert_eq!(rep.skipped_busy, 1);

        // GPC isolation (`172`) must be restored back to `190` on early HBM yield!
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(190)
        );
        let prof = store.profiles.get("dsn:0000111122223333").unwrap();
        assert_eq!(prof.status, ProfileStatus::Unprofiled);
        assert_eq!(prof.hbm_min_bad_ndiv, 0);
        assert_eq!(prof.testing_domain, ClockDomain::None);

        // Once user finishes and GPU goes idle, calibration succeeds at full 82/190.
        backend.yield_on_hbm = false;
        let rep2 = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep2.calibrated_gpus, 1);
        let prof2 = store.profiles.get("dsn:0000111122223333").unwrap();
        assert_eq!(prof2.hbm_ndiv, 82);
        assert_eq!(prof2.gpc_ndiv, 190);
    }

    #[test]
    fn exhausted_ladder_marks_failed_not_calibrated() {
        // Max good HBM is 0 -> even floor (65) fails!
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x5555, 0, 190);
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);

        let prof = store.profiles.get("dsn:0000000000005555").unwrap();
        assert_eq!(prof.status, ProfileStatus::Failed);
        assert_eq!(prof.hbm_ndiv, 0);
        assert_eq!(prof.hbm_min_bad_ndiv, 65);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            None
        );
    }

    #[test]
    fn setup_error_and_clock_not_applied_do_not_blacklist_or_certify() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x6666, 82, 190);
        backend.forced_hbm_outcome = Some(ProbeOutcome::SetupError {
            reason: "cuInit failed: 100".into(),
        });
        let mut store = ProfileStore::new();
        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);
        let prof = store.profiles.get("dsn:0000000000006666").unwrap();
        assert_eq!(prof.status, ProfileStatus::Unprofiled);
        assert_eq!(prof.hbm_min_bad_ndiv, 0);

        backend.forced_hbm_outcome = Some(ProbeOutcome::ClockNotApplied {
            requested_mhz: 1107.0,
            observed_mhz: Some(877),
        });
        let rep2 = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep2.calibrated_gpus, 0);
        let prof2 = store.profiles.get("dsn:0000000000006666").unwrap();
        assert_eq!(prof2.status, ProfileStatus::Unprofiled);
        assert_eq!(prof2.hbm_min_bad_ndiv, 0);
    }

    #[test]
    fn gp100_ga100_and_bdf_only_devices_are_not_calibrated_or_restored() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1, 82, 190);
        backend.gpus = vec![
            DiscoveredGpu {
                bdf: "0000:01:00.0".into(),
                id: "dsn:00000000000000a1".into(),
                dsn: Some(0xa1),
                uuid: None,
                minor: Some(0),
                pci_device: 0x20b0,
                family: GpuFamily::Ga100,
            },
            DiscoveredGpu {
                bdf: "0000:02:00.0".into(),
                id: "dsn:00000000000000b1".into(),
                dsn: Some(0xb1),
                uuid: None,
                minor: Some(1),
                pci_device: 0x15f8,
                family: GpuFamily::Gp100,
            },
            DiscoveredGpu {
                bdf: "0000:03:00.0".into(),
                id: "bdf:0000:03:00.0".into(),
                dsn: None,
                uuid: None,
                minor: Some(2),
                pci_device: 0x1db5,
                family: GpuFamily::Gv100,
            },
        ];
        // Pre-populate a stale BDF-only profile to prove startup never applies it.
        let mut store = ProfileStore::new();
        let mut stale = GpuProfile::new_for_gpu(&backend.gpus[2]);
        stale.hbm_ndiv = 82;
        stale.status = ProfileStatus::Calibrated;
        store.profiles.insert(stale.id.clone(), stale);

        let rep = calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();
        assert_eq!(rep.calibrated_gpus, 0);
        assert_eq!(rep.applied_gpus, 0);
        assert!(backend.maps.is_empty());
    }

    #[test]
    fn live_xid_and_gpu_id_xid48_and_backoff_demote_and_persist() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x4444_5555_6666, 82, 190);
        let mut store = ProfileStore::new();
        // Also test filtering by DSN ID!
        calibrate_gpus(
            &mut backend,
            &mut store,
            None,
            Some("dsn:0000444455556666"),
            false,
        )
        .unwrap();

        // Live SM Xid 48 demotes GPC 190 -> 184 immediately.
        let sm_ev = FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kind: FaultKind::SmFault { xid: 48 },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &sm_ev, None).unwrap());
        let prof = store.profiles.get("dsn:0000444455556666").unwrap();
        assert_eq!(prof.gpc_ndiv, 184);
        assert_eq!(prof.gpc_min_bad_ndiv, 190);
        assert_eq!(prof.demotions, 1);

        // Live GPU-ID HBM Xid 48 (as emitted by `nv_rs_ecc_dbe_xid_log`) demotes HBM 82 -> 78.
        let gpu_id_ev = FaultEvent {
            bdf: None,
            gpu_id: Some(0x0000_8100),
            kind: FaultKind::HbmEccXid { xid: 48 },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &gpu_id_ev, None).unwrap());
        let prof = store.profiles.get("dsn:0000444455556666").unwrap();
        assert_eq!(prof.hbm_ndiv, 78);
        assert_eq!(prof.hbm_min_bad_ndiv, 82);

        // Sole GV100 unattributed HBM adaptive backoff 78 -> 74 persists 74.
        let hbm_ev = FaultEvent {
            bdf: None,
            gpu_id: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 78,
                to_ndiv: 74,
            },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &hbm_ev, None).unwrap());
        let prof = store.profiles.get("dsn:0000444455556666").unwrap();
        assert_eq!(prof.hbm_ndiv, 74);
        assert_eq!(prof.hbm_min_bad_ndiv, 78);
        assert_eq!(prof.demotions, 3);
    }

    #[test]
    fn multi_gpu_unattributed_hbm_fault_does_not_guess_or_demote() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x1001, 82, 190);
        backend.gpus.push(DiscoveredGpu {
            bdf: "0000:82:00.0".into(),
            id: "dsn:0000000000001002".into(),
            dsn: Some(0x1002),
            uuid: None,
            minor: Some(1),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        });
        backend.max_good_hbm.insert("0000:82:00.0".into(), 82);
        backend.max_good_gpc.insert("0000:82:00.0".into(), 190);

        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // Unattributed backoff (bdf: None) on a 2-GV100 host MUST NOT guess or demote either GPU.
        let unattr = FaultEvent {
            bdf: None,
            gpu_id: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        };
        assert!(!handle_fault_event(&mut backend, &mut store, None, &unattr, None).unwrap());
        assert_eq!(
            store.profiles.get("dsn:0000000000001001").unwrap().hbm_ndiv,
            82
        );
        assert_eq!(
            store.profiles.get("dsn:0000000000001002").unwrap().hbm_ndiv,
            82
        );

        // Attributed backoff (bdf: Some) demotes ONLY the named GPU.
        let attr = FaultEvent {
            bdf: Some("0000:82:00.0".into()),
            gpu_id: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        };
        assert!(handle_fault_event(&mut backend, &mut store, None, &attr, None).unwrap());
        assert_eq!(
            store.profiles.get("dsn:0000000000001001").unwrap().hbm_ndiv,
            82
        );
        assert_eq!(
            store.profiles.get("dsn:0000000000001002").unwrap().hbm_ndiv,
            78
        );
    }

    #[test]
    fn apply_detects_autonomous_driver_backoff_and_skips_noop_rewrites() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x9999, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // No-op apply when hwmon matches 82 (1107 MHz): must NOT write sysfs map again!
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(1107),
                ..Default::default()
            },
        );
        let writes_before = backend
            .write_counts
            .get("v100_hbm_ndiv_map")
            .copied()
            .unwrap_or(0);
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert_eq!(
            backend
                .write_counts
                .get("v100_hbm_ndiv_map")
                .copied()
                .unwrap_or(0),
            writes_before
        );

        // Now simulate driver autonomous backoff to NDIV 78 (1053 MHz) while watch was down:
        // startup apply must sync profile downward to 78 instead of re-applying 82!
        backend.hwmon.insert(
            "0000:81:00.0".into(),
            HwmonSample {
                mem_clock_mhz: Some(1053),
                ..Default::default()
            },
        );
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        let prof = store.profiles.get("dsn:0000000000009999").unwrap();
        assert_eq!(prof.hbm_ndiv, 78);
        assert_eq!(prof.hbm_min_bad_ndiv, 82);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(78)
        );
    }

    #[test]
    fn failed_sysfs_write_during_fault_demotion_persists_lower_ceiling_first() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x8888, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        let tmp_state = std::env::temp_dir().join(format!(
            "nvdriver_tune_demote_test_{}.conf",
            crate::sys::current_pid()
        ));
        store.save_atomic(&tmp_state).unwrap();

        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), true));
        let ev = FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kind: FaultKind::HbmEccXid { xid: 63 },
        };
        assert!(handle_fault_event(&mut backend, &mut store, Some(&tmp_state), &ev, None).is_err());

        // Even though the sysfs write failed, the demoted ceiling (78) + pending_sync_hbm
        // were persisted to disk first, so restart applies 78 rather than replaying 82!
        let mut reloaded = ProfileStore::load(&tmp_state).unwrap();
        let prof = reloaded.profiles.get("dsn:0000000000008888").unwrap();
        assert_eq!(prof.hbm_ndiv, 78);
        assert!(prof.pending_sync_hbm);
        assert!(!prof.pending_sync_gpc);

        reconcile_and_apply(&mut backend, &mut reloaded, Some(&tmp_state)).unwrap();
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(78)
        );
        assert!(
            !reloaded
                .profiles
                .get("dsn:0000000000008888")
                .unwrap()
                .pending_sync_hbm
        );

        let _ = std::fs::remove_file(&tmp_state);
    }

    #[test]
    fn retry_after_sysfs_write_failure_syncs_without_double_demoting() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x8899, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), true));
        let mut retry_events = VecDeque::from([BoundFaultEvent {
            gpu_id: "dsn:0000000000008899".into(),
            event: FaultEvent {
                bdf: Some("0000:81:00.0".into()),
                gpu_id: None,
                kind: FaultKind::HbmEccXid { xid: 63 },
            },
        }]);
        let mut needs_resync = false;

        // First call commits 82 -> 78 durably, fails sysfs write, and marks `needs_resync = true`
        // WITHOUT putting the FaultEvent back on `retry_events`.
        process_retry_events(
            &mut backend,
            &mut store,
            None,
            &mut retry_events,
            &mut needs_resync,
            None,
        );
        assert!(retry_events.is_empty());
        assert!(needs_resync);
        assert_eq!(
            store.profiles.get("dsn:0000000000008899").unwrap().hbm_ndiv,
            78
        );

        // Second call retries ONLY sysfs sync and leaves the GPU at 78 (not double-demoted to 74!).
        process_retry_events(
            &mut backend,
            &mut store,
            None,
            &mut retry_events,
            &mut needs_resync,
            None,
        );
        assert!(!needs_resync);
        let prof = store.profiles.get("dsn:0000000000008899").unwrap();
        assert_eq!(prof.hbm_ndiv, 78);
        assert_eq!(prof.demotions, 1);
        assert_eq!(
            backend
                .maps
                .get("v100_hbm_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(78)
        );
    }

    #[test]
    fn durable_pending_retire_bdf_survives_failed_map_write_and_retries() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x9901, 82, 190);
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // Card moves to 0000:b3:00.0, and the first map write fails.
        backend.gpus[0].bdf = "0000:b3:00.0".into();
        backend.fail_next_write = Some(("v100_p0_gpc_ndiv_map".into(), true));
        assert!(reconcile_and_apply(&mut backend, &mut store, None).is_err());

        // `pending_retire_bdfs` MUST retain all unfinished old slots across repeated moves.
        assert_eq!(
            store
                .profiles
                .get("dsn:0000000000009901")
                .unwrap()
                .pending_retire_bdfs,
            vec!["0000:81:00.0".to_string()]
        );

        // Move a second time before the first retirement finishes: BOTH old slots must be retained!
        backend.gpus[0].bdf = "0000:c4:00.0".into();
        reconcile_and_apply(&mut backend, &mut store, None).unwrap();
        assert!(store
            .profiles
            .get("dsn:0000000000009901")
            .unwrap()
            .pending_retire_bdfs
            .is_empty());
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            None
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:b3:00.0")),
            None
        );
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:c4:00.0")),
            Some(190)
        );
    }

    #[test]
    fn queued_fault_drained_before_probe_prevents_writing_blacklisted_candidate() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x9902, 82, 190);
        // Queue an attributed backoff 82 -> 78 before calibration starts.
        backend.kmsg.push(FaultEvent {
            bdf: Some("0000:81:00.0".into()),
            gpu_id: None,
            kind: FaultKind::HbmAdaptiveBackoff {
                from_ndiv: 82,
                to_ndiv: 78,
            },
        });
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        // Candidate 82 must have been skipped (blacklisted by the queued fault); 78 selected.
        let prof = store.profiles.get("dsn:0000000000009902").unwrap();
        assert_eq!(prof.hbm_min_bad_ndiv, 82);
        assert_eq!(prof.hbm_ndiv, 78);
    }

    #[test]
    fn respects_manual_modprobe_overrides_and_pmu_volt_cap() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x7777_8888_9999, 82, 190);
        backend.pmu_volt = false;
        backend.overrides.global_params.push("v100_hbm_ndiv".into());
        let mut store = ProfileStore::new();
        calibrate_gpus(&mut backend, &mut store, None, None, false).unwrap();

        assert!(!backend.maps.contains_key("v100_hbm_ndiv_map"));
        assert_eq!(
            backend
                .maps
                .get("v100_p0_gpc_ndiv_map")
                .and_then(|m| m.effective_value("0000:81:00.0")),
            Some(172)
        );
    }

    #[test]
    fn confirmed_write_rejection_clears_crash_breadcrumb() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x7777, 82, 190);
        let mut store = ProfileStore::new();
        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), true));

        assert!(calibrate_gpus(&mut backend, &mut store, None, None, false).is_err());
        let prof = store.profiles.get("dsn:0000000000007777").unwrap();
        assert_eq!(prof.testing_domain, ClockDomain::None);
        assert_eq!(prof.testing_ndiv, 0);
        assert_eq!(prof.hbm_min_bad_ndiv, 0);
    }

    #[test]
    fn uncertain_write_failure_retains_crash_breadcrumb() {
        let mut backend = MockBackend::with_v100("0000:81:00.0", 0x7778, 82, 190);
        let mut store = ProfileStore::new();
        backend.fail_next_write = Some(("v100_hbm_ndiv_map".into(), false));

        assert!(calibrate_gpus(&mut backend, &mut store, None, None, false).is_err());
        let prof = store.profiles.get("dsn:0000000000007778").unwrap();
        assert_eq!(prof.testing_domain, ClockDomain::Hbm);
        assert_eq!(prof.testing_ndiv, 82);
    }
}
