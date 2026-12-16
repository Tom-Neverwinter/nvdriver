//! Atomic persistent per-GPU silicon profile store with crash-breadcrumb recovery.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::os::fd::AsRawFd;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::gpu::{DiscoveredGpu, GpuFamily};
use crate::sys;

pub const DEFAULT_STATE_PATH: &str = "/var/lib/nvdriver/profiles.conf";
pub const SCHEMA_VERSION: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileStatus {
    Unprofiled,
    Probing,
    Calibrated,
    Demoted,
    /// Calibration exhausted all allowed rungs (or the floor rung crashed) — no validated override.
    Failed,
}

impl ProfileStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Unprofiled => "unprofiled",
            Self::Probing => "probing",
            Self::Calibrated => "calibrated",
            Self::Demoted => "demoted",
            Self::Failed => "failed",
        }
    }

    pub fn try_parse(s: &str) -> Option<Self> {
        match s.trim() {
            "unprofiled" => Some(Self::Unprofiled),
            "probing" => Some(Self::Probing),
            "calibrated" => Some(Self::Calibrated),
            "demoted" => Some(Self::Demoted),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClockDomain {
    None,
    Hbm,
    Gpc,
}

impl ClockDomain {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Hbm => "hbm",
            Self::Gpc => "gpc",
        }
    }

    pub fn try_parse(s: &str) -> Option<Self> {
        match s.trim() {
            "none" => Some(Self::None),
            "hbm" => Some(Self::Hbm),
            "gpc" => Some(Self::Gpc),
            _ => None,
        }
    }
}

/// Target action for a pending or immediate clock-map restoration, distinguishing removing a
/// per-BDF entry (`Remove`) from explicitly restoring a numeric value including `0` (`Set(0)`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RestoreTarget {
    Remove,
    Set(u16),
}

impl RestoreTarget {
    pub fn format(self) -> String {
        match self {
            Self::Remove => "remove".to_string(),
            Self::Set(v) => v.to_string(),
        }
    }
}

/// Error returned by [`ProfileStore::save_atomic_classified`] distinguishing failures before the
/// atomic rename (old file untouched) from post-rename directory-sync errors (new file visible).
#[derive(Debug)]
pub struct SaveAtomicError {
    pub committed_rename: bool,
    pub io_error: io::Error,
}

/// Persisted capability record for one physical GPU (keyed by hardware DSN/UUID).
#[derive(Clone, Debug, PartialEq)]
pub struct GpuProfile {
    pub id: String,
    pub family: GpuFamily,
    pub pci_device: u16,
    pub last_bdf: String,
    pub uuid: Option<String>,
    pub status: ProfileStatus,
    /// Selected stable HBM NDIV (0 = stock / unset).
    pub hbm_ndiv: u16,
    /// Lowest HBM NDIV known to be unstable (0 = none known). Never probe >= this value.
    pub hbm_min_bad_ndiv: u16,
    /// Selected stable P0 GPC NDIV (0 = safe driver default / unset).
    pub gpc_ndiv: u16,
    /// Lowest GPC NDIV known to be unstable (0 = none known). Never probe >= this value.
    pub gpc_min_bad_ndiv: u16,
    /// Measured HBM streaming verify bandwidth in GB/s (0.0 if not measured).
    pub hbm_bw_gbps: f32,
    /// Measured SM LRF/FMA throughput in GFLOPS (0.0 if not measured).
    pub sm_gflops: f32,
    /// Crash breadcrumb written before probing a candidate rung; cleared once the rung finishes.
    pub testing_domain: ClockDomain,
    pub testing_ndiv: u16,
    /// Pending HBM map restoration after an interrupted probe or failed restore write.
    pub pending_restore_hbm: Option<RestoreTarget>,
    /// Pending GPC map restoration after an interrupted probe or failed restore write.
    pub pending_restore_gpc: Option<RestoreTarget>,
    /// True when an HBM demotion was persisted durably before sysfs application succeeded.
    pub pending_sync_hbm: bool,
    /// True when a GPC demotion was persisted durably before sysfs application succeeded.
    pub pending_sync_gpc: bool,
    /// Old PCI BDFs whose kernel map entries must be retired after this card moved slots;
    /// each entry is retained until both HBM and GPC map retirements succeed.
    pub pending_retire_bdfs: Vec<String>,
    /// Total runtime demotions (crash breadcrumbs or live Xid/ECC ratchets).
    pub demotions: u32,
    pub updated_epoch: u64,
}

impl GpuProfile {
    pub fn new_for_gpu(gpu: &DiscoveredGpu) -> Self {
        Self {
            id: gpu.id.clone(),
            family: gpu.family,
            pci_device: gpu.pci_device,
            last_bdf: gpu.bdf.clone(),
            uuid: gpu.uuid.clone(),
            status: ProfileStatus::Unprofiled,
            hbm_ndiv: 0,
            hbm_min_bad_ndiv: 0,
            gpc_ndiv: 0,
            gpc_min_bad_ndiv: 0,
            hbm_bw_gbps: 0.0,
            sm_gflops: 0.0,
            testing_domain: ClockDomain::None,
            testing_ndiv: 0,
            pending_restore_hbm: None,
            pending_restore_gpc: None,
            pending_sync_hbm: false,
            pending_sync_gpc: false,
            pending_retire_bdfs: Vec::new(),
            demotions: 0,
            updated_epoch: now_epoch(),
        }
    }

    /// True if this profile is keyed by a hardware-bound identifier (`dsn:` or `uuid:`) rather
    /// than a slot-only `bdf:` fallback.
    pub fn has_stable_identity(&self) -> bool {
        !self.id.starts_with("bdf:")
    }

    pub fn touch_metadata(&mut self, gpu: &DiscoveredGpu) {
        self.family = gpu.family;
        self.pci_device = gpu.pci_device;
        self.last_bdf = gpu.bdf.clone();
        if gpu.uuid.is_some() {
            self.uuid = gpu.uuid.clone();
        }
    }

    /// True if `ndiv` is strictly below any previously failed HBM rung.
    pub fn is_hbm_allowed(&self, ndiv: u16) -> bool {
        self.hbm_min_bad_ndiv == 0 || ndiv < self.hbm_min_bad_ndiv
    }

    /// True if `ndiv` is strictly below any previously failed GPC rung.
    pub fn is_gpc_allowed(&self, ndiv: u16) -> bool {
        self.gpc_min_bad_ndiv == 0 || ndiv < self.gpc_min_bad_ndiv
    }

    /// Records a bad HBM NDIV (lowering `hbm_min_bad_ndiv` monotonically).
    pub fn record_bad_hbm(&mut self, bad_ndiv: u16) {
        if bad_ndiv == 0 {
            return;
        }
        if self.hbm_min_bad_ndiv == 0 || bad_ndiv < self.hbm_min_bad_ndiv {
            self.hbm_min_bad_ndiv = bad_ndiv;
        }
    }

    /// Records a bad GPC NDIV (lowering `gpc_min_bad_ndiv` monotonically).
    pub fn record_bad_gpc(&mut self, bad_ndiv: u16) {
        if bad_ndiv == 0 {
            return;
        }
        if self.gpc_min_bad_ndiv == 0 || bad_ndiv < self.gpc_min_bad_ndiv {
            self.gpc_min_bad_ndiv = bad_ndiv;
        }
    }

    /// Reconciles an interrupted probe breadcrumb (e.g. kernel panic / reset mid-benchmark):
    /// blacklists `testing_ndiv` and steps down to the next lower allowed rung below it.
    /// If no lower allowed rung exists (e.g. the floor rung itself crashed), clears the override
    /// (`0`), schedules removal of any per-BDF sysfs entry, and marks the profile `Failed` so the
    /// failed floor is never re-applied or re-probed automatically.
    pub fn reconcile_crash_breadcrumb(&mut self, pmu_volt_enabled: bool) -> bool {
        if self.testing_domain == ClockDomain::None || self.testing_ndiv == 0 {
            return false;
        }
        let bad = self.testing_ndiv;
        let mut exhausted = false;
        match self.testing_domain {
            ClockDomain::Hbm => {
                self.record_bad_hbm(bad);
                if self.hbm_ndiv == 0 || self.hbm_ndiv >= bad {
                    match self.family.next_lower_hbm(bad) {
                        Some(next) if self.is_hbm_allowed(next) => {
                            self.hbm_ndiv = next;
                            self.pending_sync_hbm = true;
                        }
                        _ => {
                            self.hbm_ndiv = 0;
                            self.pending_restore_hbm = Some(RestoreTarget::Remove);
                            exhausted = true;
                        }
                    }
                }
            }
            ClockDomain::Gpc => {
                self.record_bad_gpc(bad);
                if self.gpc_ndiv == 0 || self.gpc_ndiv >= bad {
                    match self.family.next_lower_gpc(bad, pmu_volt_enabled) {
                        Some(next) if self.is_gpc_allowed(next) => {
                            self.gpc_ndiv = next;
                            self.pending_sync_gpc = true;
                        }
                        _ => {
                            self.gpc_ndiv = 0;
                            self.pending_restore_gpc = Some(RestoreTarget::Remove);
                            exhausted = true;
                        }
                    }
                }
            }
            ClockDomain::None => {}
        }
        self.testing_domain = ClockDomain::None;
        self.testing_ndiv = 0;
        self.status = if exhausted {
            ProfileStatus::Failed
        } else {
            ProfileStatus::Demoted
        };
        self.demotions = self.demotions.saturating_add(1);
        self.updated_epoch = now_epoch();
        true
    }

    /// Steps HBM down one rung in response to a live ECC/Xid/backoff fault.
    /// Returns `Some(new_ndiv)` if the stored ceiling changed (`Some(0)` means no allowed rung
    /// remains and any per-BDF override should be removed).
    pub fn demote_hbm(
        &mut self,
        observed_bad: Option<u16>,
        explicit_target: Option<u16>,
    ) -> Option<u16> {
        let floor = self.family.stock_hbm_ndiv();
        if floor == 0 {
            return None;
        }
        let current = if self.hbm_ndiv != 0 {
            self.hbm_ndiv
        } else {
            observed_bad.unwrap_or(floor)
        };
        if let Some(bad) = observed_bad {
            if bad > floor {
                self.record_bad_hbm(bad);
            }
        } else if current > floor {
            self.record_bad_hbm(current);
        }
        let candidate = if let Some(target) = explicit_target {
            target.max(floor).min(current)
        } else {
            self.family.next_lower_hbm(current).unwrap_or(floor)
        };
        // Never select or re-apply a rung that is already blacklisted (including a blacklisted floor).
        let allowed_next = if self.is_hbm_allowed(candidate) {
            Some(candidate)
        } else {
            self.family
                .hbm_ladder()
                .iter()
                .copied()
                .find(|&n| n <= candidate && self.is_hbm_allowed(n))
        };
        match allowed_next {
            Some(next) => {
                if next >= current && self.hbm_ndiv != 0 {
                    return None;
                }
                self.hbm_ndiv = next;
                // A newer non-terminal HBM demotion supersedes any stale interrupted-probe restore.
                self.pending_restore_hbm = None;
                self.status = ProfileStatus::Demoted;
                self.demotions = self.demotions.saturating_add(1);
                self.updated_epoch = now_epoch();
                Some(next)
            }
            None => {
                // No allowed rung remains (even the floor is blacklisted): keep/clear to 0.
                if self.hbm_ndiv == 0 {
                    return None;
                }
                self.hbm_ndiv = 0;
                self.pending_restore_hbm = Some(RestoreTarget::Remove);
                self.status = ProfileStatus::Failed;
                self.demotions = self.demotions.saturating_add(1);
                self.updated_epoch = now_epoch();
                Some(0)
            }
        }
    }

    /// Steps P0 GPC down one rung in response to a live SM ECC / Xid 13 / Xid 48 fault.
    /// Returns `Some(new_ndiv)` if the stored ceiling changed (`Some(0)` means no allowed rung
    /// remains and any per-BDF override should be removed).
    pub fn demote_gpc(&mut self, pmu_volt_enabled: bool) -> Option<u16> {
        let floor = self.family.safe_gpc_ndiv();
        if floor == 0 {
            return None;
        }
        let current = if self.gpc_ndiv != 0 {
            self.gpc_ndiv
        } else {
            // If unprofiled/defaulted and faulted, try capping at safe floor (if allowed).
            floor
        };
        if current > floor {
            self.record_bad_gpc(current);
        }
        let candidate = self
            .family
            .next_lower_gpc(current, pmu_volt_enabled)
            .unwrap_or(floor);
        let allowed_next = if self.is_gpc_allowed(candidate) {
            Some(candidate)
        } else {
            self.family
                .gpc_ladder(pmu_volt_enabled)
                .iter()
                .copied()
                .find(|&n| n <= candidate && self.is_gpc_allowed(n))
        };
        match allowed_next {
            Some(next) => {
                if next >= current && self.gpc_ndiv == next {
                    return None;
                }
                self.gpc_ndiv = next;
                // A newer non-terminal GPC demotion supersedes any stale interrupted-probe restore.
                self.pending_restore_gpc = None;
                self.status = ProfileStatus::Demoted;
                self.demotions = self.demotions.saturating_add(1);
                self.updated_epoch = now_epoch();
                Some(next)
            }
            None => {
                if self.gpc_ndiv == 0 {
                    return None;
                }
                self.gpc_ndiv = 0;
                self.pending_restore_gpc = Some(RestoreTarget::Remove);
                self.status = ProfileStatus::Failed;
                self.demotions = self.demotions.saturating_add(1);
                self.updated_epoch = now_epoch();
                Some(0)
            }
        }
    }
}

/// Collection of per-GPU profiles persisted in `profiles.conf`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ProfileStore {
    pub schema_version: u32,
    pub profiles: BTreeMap<String, GpuProfile>,
}

fn parse_err(line_no: usize, msg: impl std::fmt::Display) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!("profiles.conf line {line_no}: {msg}"),
    )
}

fn parse_restore_target(val: &str, line_no: usize, key: &str) -> io::Result<Option<RestoreTarget>> {
    if val.is_empty() || val == "none" {
        Ok(None)
    } else if val == "remove" {
        Ok(Some(RestoreTarget::Remove))
    } else {
        val.parse::<u16>()
            .map(|n| Some(RestoreTarget::Set(n)))
            .map_err(|_| parse_err(line_no, format!("invalid {key}: {val:?}")))
    }
}

fn parse_bool_field(val: &str, line_no: usize, key: &str) -> io::Result<bool> {
    match val {
        "true" | "1" => Ok(true),
        "false" | "0" => Ok(false),
        _ => Err(parse_err(line_no, format!("invalid {key}: {val:?}"))),
    }
}

impl ProfileStore {
    pub fn new() -> Self {
        Self {
            schema_version: SCHEMA_VERSION,
            profiles: BTreeMap::new(),
        }
    }

    /// Loads `profiles.conf`, returning an empty store ONLY for `ErrorKind::NotFound`.
    /// Malformed fields, corrupt recovery breadcrumbs, and unsupported schema versions return
    /// an `InvalidData` error.
    pub fn load(path: &Path) -> io::Result<Self> {
        match fs::read_to_string(path) {
            Ok(text) => Self::parse(&text),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(Self::new()),
            Err(e) => Err(e),
        }
    }

    pub fn parse(text: &str) -> io::Result<Self> {
        let mut store = Self::new();
        let mut cur_id: Option<String> = None;
        let mut saw_schema = false;
        let mut saw_content = false;

        for (idx, raw_line) in text.lines().enumerate() {
            let line_no = idx + 1;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            saw_content = true;
            if line.starts_with('[') {
                let sec = line
                    .strip_prefix('[')
                    .and_then(|l| l.strip_suffix(']'))
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        parse_err(line_no, format!("malformed section header: {line:?}"))
                    })?;
                let id = sec.to_string();
                store
                    .profiles
                    .entry(id.clone())
                    .or_insert_with(|| GpuProfile {
                        id: id.clone(),
                        family: GpuFamily::Other,
                        pci_device: 0,
                        last_bdf: String::new(),
                        uuid: None,
                        status: ProfileStatus::Unprofiled,
                        hbm_ndiv: 0,
                        hbm_min_bad_ndiv: 0,
                        gpc_ndiv: 0,
                        gpc_min_bad_ndiv: 0,
                        hbm_bw_gbps: 0.0,
                        sm_gflops: 0.0,
                        testing_domain: ClockDomain::None,
                        testing_ndiv: 0,
                        pending_restore_hbm: None,
                        pending_restore_gpc: None,
                        pending_sync_hbm: false,
                        pending_sync_gpc: false,
                        pending_retire_bdfs: Vec::new(),
                        demotions: 0,
                        updated_epoch: 0,
                    });
                cur_id = Some(id);
                continue;
            }
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| parse_err(line_no, format!("expected key = value, got {line:?}")))?;
            let key = k.trim();
            let val = v.trim();
            if cur_id.is_none() {
                if key == "schema_version" {
                    let ver = val.parse::<u32>().map_err(|_| {
                        parse_err(line_no, format!("invalid schema_version: {val:?}"))
                    })?;
                    if ver != 1 && ver != SCHEMA_VERSION {
                        return Err(parse_err(
                            line_no,
                            format!(
                                "unsupported schema_version {ver} (supported: 1..={SCHEMA_VERSION})"
                            ),
                        ));
                    }
                    store.schema_version = ver;
                    saw_schema = true;
                    continue;
                }
                return Err(parse_err(
                    line_no,
                    format!("unexpected top-level key {key:?} outside profile section"),
                ));
            }
            let prof = cur_id
                .as_ref()
                .and_then(|id| store.profiles.get_mut(id))
                .expect("section inserted above");
            match key {
                "family" => {
                    prof.family = GpuFamily::try_parse(val)
                        .ok_or_else(|| parse_err(line_no, format!("invalid family: {val:?}")))?;
                }
                "pci_device" => {
                    let hex = val
                        .strip_prefix("0x")
                        .or_else(|| val.strip_prefix("0X"))
                        .unwrap_or(val);
                    prof.pci_device = u16::from_str_radix(hex, 16)
                        .map_err(|_| parse_err(line_no, format!("invalid pci_device: {val:?}")))?;
                }
                "last_bdf" => prof.last_bdf = val.to_string(),
                "uuid" => {
                    prof.uuid = if val.is_empty() {
                        None
                    } else {
                        Some(val.to_string())
                    };
                }
                "status" => {
                    prof.status = ProfileStatus::try_parse(val)
                        .ok_or_else(|| parse_err(line_no, format!("invalid status: {val:?}")))?;
                }
                "hbm_ndiv" => {
                    prof.hbm_ndiv = val
                        .parse::<u16>()
                        .map_err(|_| parse_err(line_no, format!("invalid hbm_ndiv: {val:?}")))?;
                }
                "hbm_min_bad_ndiv" => {
                    prof.hbm_min_bad_ndiv = val.parse::<u16>().map_err(|_| {
                        parse_err(line_no, format!("invalid hbm_min_bad_ndiv: {val:?}"))
                    })?;
                }
                "gpc_ndiv" => {
                    prof.gpc_ndiv = val
                        .parse::<u16>()
                        .map_err(|_| parse_err(line_no, format!("invalid gpc_ndiv: {val:?}")))?;
                }
                "gpc_min_bad_ndiv" => {
                    prof.gpc_min_bad_ndiv = val.parse::<u16>().map_err(|_| {
                        parse_err(line_no, format!("invalid gpc_min_bad_ndiv: {val:?}"))
                    })?;
                }
                "hbm_bw_gbps" => {
                    let n = val
                        .parse::<f32>()
                        .map_err(|_| parse_err(line_no, format!("invalid hbm_bw_gbps: {val:?}")))?;
                    if !n.is_finite() {
                        return Err(parse_err(
                            line_no,
                            format!("non-finite hbm_bw_gbps: {val:?}"),
                        ));
                    }
                    prof.hbm_bw_gbps = n;
                }
                "sm_gflops" => {
                    let n = val
                        .parse::<f32>()
                        .map_err(|_| parse_err(line_no, format!("invalid sm_gflops: {val:?}")))?;
                    if !n.is_finite() {
                        return Err(parse_err(line_no, format!("non-finite sm_gflops: {val:?}")));
                    }
                    prof.sm_gflops = n;
                }
                "testing_domain" => {
                    prof.testing_domain = ClockDomain::try_parse(val).ok_or_else(|| {
                        parse_err(line_no, format!("invalid testing_domain: {val:?}"))
                    })?;
                }
                "testing_ndiv" => {
                    prof.testing_ndiv = val.parse::<u16>().map_err(|_| {
                        parse_err(line_no, format!("invalid testing_ndiv: {val:?}"))
                    })?;
                }
                "pending_restore_hbm" => {
                    prof.pending_restore_hbm =
                        parse_restore_target(val, line_no, "pending_restore_hbm")?;
                }
                "pending_restore_gpc" => {
                    prof.pending_restore_gpc =
                        parse_restore_target(val, line_no, "pending_restore_gpc")?;
                }
                "pending_sysfs_sync" => {
                    let flag = parse_bool_field(val, line_no, "pending_sysfs_sync")?;
                    prof.pending_sync_hbm = flag;
                    prof.pending_sync_gpc = flag;
                }
                "pending_sync_hbm" => {
                    prof.pending_sync_hbm = parse_bool_field(val, line_no, "pending_sync_hbm")?;
                }
                "pending_sync_gpc" => {
                    prof.pending_sync_gpc = parse_bool_field(val, line_no, "pending_sync_gpc")?;
                }
                "pending_retire_bdf" | "pending_retire_bdfs" => {
                    for part in val.split(',') {
                        let b = part.trim();
                        if !b.is_empty()
                            && b != "none"
                            && !prof.pending_retire_bdfs.iter().any(|x| x == b)
                        {
                            prof.pending_retire_bdfs.push(b.to_string());
                        }
                    }
                }
                "demotions" => {
                    prof.demotions = val
                        .parse::<u32>()
                        .map_err(|_| parse_err(line_no, format!("invalid demotions: {val:?}")))?;
                }
                "updated_epoch" => {
                    prof.updated_epoch = val.parse::<u64>().map_err(|_| {
                        parse_err(line_no, format!("invalid updated_epoch: {val:?}"))
                    })?;
                }
                _ => {
                    return Err(parse_err(line_no, format!("unknown profile key {key:?}")));
                }
            }
        }
        if saw_content && !saw_schema {
            return Err(parse_err(1, "missing required schema_version header"));
        }
        // Cross-field breadcrumb validation: reject half-populated breadcrumbs in all schemas,
        // and require a complete (domain, ndiv) pair for `status=probing` in schema >= 2 while
        // still accepting schema-1 files written by earlier versions after clearing breadcrumbs.
        for prof in store.profiles.values() {
            let has_domain = prof.testing_domain != ClockDomain::None;
            let has_ndiv = prof.testing_ndiv != 0;
            if has_domain != has_ndiv {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "profiles.conf [{}]: incomplete crash breadcrumb (testing_domain={}, testing_ndiv={})",
                        prof.id,
                        prof.testing_domain.as_str(),
                        prof.testing_ndiv
                    ),
                ));
            }
            if store.schema_version >= 2 && prof.status == ProfileStatus::Probing && !has_domain {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!(
                        "profiles.conf [{}]: status=probing requires non-empty testing_domain and testing_ndiv",
                        prof.id
                    ),
                ));
            }
        }
        Ok(store)
    }

    pub fn serialize(&self) -> String {
        let mut out = String::new();
        out.push_str("# Managed by nvdriver-tune (per-GPU silicon capability store)\n");
        out.push_str(&format!("schema_version = {}\n", SCHEMA_VERSION));
        for p in self.profiles.values() {
            out.push('\n');
            out.push_str(&format!("[{}]\n", p.id));
            out.push_str(&format!("family = {}\n", p.family.as_str()));
            out.push_str(&format!("pci_device = 0x{:04x}\n", p.pci_device));
            out.push_str(&format!("last_bdf = {}\n", p.last_bdf));
            if let Some(u) = &p.uuid {
                out.push_str(&format!("uuid = {u}\n"));
            }
            out.push_str(&format!("status = {}\n", p.status.as_str()));
            out.push_str(&format!("hbm_ndiv = {}\n", p.hbm_ndiv));
            out.push_str(&format!("hbm_min_bad_ndiv = {}\n", p.hbm_min_bad_ndiv));
            out.push_str(&format!("gpc_ndiv = {}\n", p.gpc_ndiv));
            out.push_str(&format!("gpc_min_bad_ndiv = {}\n", p.gpc_min_bad_ndiv));
            out.push_str(&format!("hbm_bw_gbps = {:.1}\n", p.hbm_bw_gbps));
            out.push_str(&format!("sm_gflops = {:.1}\n", p.sm_gflops));
            out.push_str(&format!("testing_domain = {}\n", p.testing_domain.as_str()));
            out.push_str(&format!("testing_ndiv = {}\n", p.testing_ndiv));
            if let Some(v) = p.pending_restore_hbm {
                out.push_str(&format!("pending_restore_hbm = {}\n", v.format()));
            }
            if let Some(v) = p.pending_restore_gpc {
                out.push_str(&format!("pending_restore_gpc = {}\n", v.format()));
            }
            if p.pending_sync_hbm {
                out.push_str("pending_sync_hbm = true\n");
            }
            if p.pending_sync_gpc {
                out.push_str("pending_sync_gpc = true\n");
            }
            if !p.pending_retire_bdfs.is_empty() {
                out.push_str(&format!(
                    "pending_retire_bdfs = {}\n",
                    p.pending_retire_bdfs.join(",")
                ));
            }
            out.push_str(&format!("demotions = {}\n", p.demotions));
            out.push_str(&format!("updated_epoch = {}\n", p.updated_epoch));
        }
        out
    }

    /// Writes `profiles.conf` durably, classifying whether any failure occurred BEFORE or AFTER
    /// the atomic `rename` so fault-demotion callers never replay an already-committed decision.
    pub fn save_atomic_classified(&self, path: &Path) -> Result<(), SaveAtomicError> {
        let pre = |io_error| SaveAtomicError {
            committed_rename: false,
            io_error,
        };
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        fs::create_dir_all(parent).map_err(pre)?;
        // Open parent directory BEFORE committing so we never rename without being able to fsync.
        let dir = File::open(parent).map_err(pre)?;
        let tmp = tmp_path(path);
        let mut cleanup = TempFileGuard {
            path: tmp.clone(),
            armed: true,
        };
        {
            let mut f = OpenOptions::new()
                .create(true)
                .truncate(true)
                .write(true)
                .open(&tmp)
                .map_err(pre)?;
            f.write_all(self.serialize().as_bytes()).map_err(pre)?;
            f.sync_all().map_err(pre)?;
        }
        fs::rename(&tmp, path).map_err(pre)?;
        cleanup.armed = false;
        dir.sync_all().map_err(|io_error| SaveAtomicError {
            committed_rename: true,
            io_error,
        })?;
        Ok(())
    }

    /// Writes `profiles.conf` durably (`open parent dir` -> `write` -> `sync_all` -> atomic
    /// `rename` -> parent `dir.sync_all`), removing the temporary file if any step fails.
    pub fn save_atomic(&self, path: &Path) -> io::Result<()> {
        self.save_atomic_classified(path).map_err(|e| e.io_error)
    }

    /// Finds a mutable profile by its current/last PCI BDF.
    pub fn find_by_bdf_mut(&mut self, bdf: &str) -> Option<&mut GpuProfile> {
        self.profiles.values_mut().find(|p| p.last_bdf == bdf)
    }
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn tmp_path(path: &Path) -> PathBuf {
    let mut s = path.as_os_str().to_os_string();
    s.push(format!(".tmp.{}", sys::current_pid()));
    PathBuf::from(s)
}

/// Exclusive advisory `flock` guard protecting `profiles.conf` across concurrent invocations.
pub struct StateLock {
    file: File,
}

impl StateLock {
    pub fn acquire(state_path: &Path) -> io::Result<Self> {
        let parent = match state_path.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        fs::create_dir_all(parent)?;
        let mut lock_os = state_path.as_os_str().to_os_string();
        lock_os.push(".lock");
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(PathBuf::from(lock_os))?;
        let rc = unsafe { sys::flock(file.as_raw_fd(), sys::LOCK_EX) };
        if rc != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(Self { file })
    }
}

impl Drop for StateLock {
    fn drop(&mut self) {
        unsafe {
            let _ = sys::flock(self.file.as_raw_fd(), sys::LOCK_UN);
        }
    }
}

pub fn now_epoch() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gpu() -> DiscoveredGpu {
        DiscoveredGpu {
            bdf: "0000:81:00.0".into(),
            id: "dsn:0123456789abcdef".into(),
            dsn: Some(0x0123_4567_89ab_cdef),
            uuid: Some("GPU-11223344-5566-7788-99aa-bbccddeeff00".into()),
            minor: Some(0),
            pci_device: 0x1db5,
            family: GpuFamily::Gv100,
        }
    }

    #[test]
    fn round_trip_serialize_and_parse() {
        let mut store = ProfileStore::new();
        let mut prof = GpuProfile::new_for_gpu(&sample_gpu());
        prof.status = ProfileStatus::Calibrated;
        prof.hbm_ndiv = 78;
        prof.hbm_min_bad_ndiv = 82;
        prof.gpc_ndiv = 184;
        prof.gpc_min_bad_ndiv = 190;
        prof.hbm_bw_gbps = 912.5;
        prof.sm_gflops = 14123.4;
        prof.pending_restore_hbm = Some(RestoreTarget::Set(74));
        prof.pending_restore_gpc = Some(RestoreTarget::Set(0));
        prof.pending_sync_hbm = true;
        prof.pending_retire_bdfs = vec!["0000:80:00.0".into(), "0000:81:00.0".into()];
        prof.demotions = 2;
        store.profiles.insert(prof.id.clone(), prof.clone());

        let text = store.serialize();
        let parsed = ProfileStore::parse(&text).unwrap();
        assert_eq!(parsed.schema_version, SCHEMA_VERSION);
        let p2 = parsed.profiles.get(&prof.id).unwrap();
        assert_eq!(p2.hbm_ndiv, 78);
        assert_eq!(p2.hbm_min_bad_ndiv, 82);
        assert_eq!(p2.gpc_ndiv, 184);
        assert_eq!(p2.gpc_min_bad_ndiv, 190);
        assert_eq!(p2.pending_restore_hbm, Some(RestoreTarget::Set(74)));
        assert_eq!(p2.pending_restore_gpc, Some(RestoreTarget::Set(0)));
        assert!(p2.pending_sync_hbm);
        assert!(!p2.pending_sync_gpc);
        assert_eq!(
            p2.pending_retire_bdfs,
            vec!["0000:80:00.0".to_string(), "0000:81:00.0".to_string()]
        );
        assert_eq!(p2.status, ProfileStatus::Calibrated);
        assert_eq!(p2.demotions, 2);
    }

    #[test]
    fn parse_rejects_malformed_recovery_fields_and_incomplete_breadcrumbs() {
        let bad_testing = "schema_version = 1\n[dsn:1]\ntesting_ndiv = 82x\n";
        assert_eq!(
            ProfileStore::parse(bad_testing).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let bad_domain = "schema_version = 1\n[dsn:1]\ntesting_domain = bogus\n";
        assert_eq!(
            ProfileStore::parse(bad_domain).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let bad_min = "schema_version = 1\n[dsn:1]\nhbm_min_bad_ndiv = nope\n";
        assert_eq!(
            ProfileStore::parse(bad_min).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let bad_schema = "schema_version = 99\n";
        assert_eq!(
            ProfileStore::parse(bad_schema).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        // Probing without a complete breadcrumb must be rejected.
        let incomplete_probing = "schema_version = 2\n[dsn:1]\nstatus = probing\ntesting_domain = none\ntesting_ndiv = 0\n";
        assert_eq!(
            ProfileStore::parse(incomplete_probing).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
        let half_breadcrumb = "schema_version = 2\n[dsn:1]\nstatus = probing\ntesting_domain = hbm\ntesting_ndiv = 0\n";
        assert_eq!(
            ProfileStore::parse(half_breadcrumb).unwrap_err().kind(),
            io::ErrorKind::InvalidData
        );
    }

    #[test]
    fn crash_breadcrumb_blacklists_failed_rung_and_steps_down() {
        let mut prof = GpuProfile::new_for_gpu(&sample_gpu());
        prof.testing_domain = ClockDomain::Gpc;
        prof.testing_ndiv = 190;
        prof.status = ProfileStatus::Probing;

        assert!(prof.reconcile_crash_breadcrumb(true));
        assert_eq!(prof.testing_domain, ClockDomain::None);
        assert_eq!(prof.testing_ndiv, 0);
        assert_eq!(prof.gpc_min_bad_ndiv, 190);
        assert_eq!(prof.gpc_ndiv, 184);
        assert_eq!(prof.status, ProfileStatus::Demoted);
        assert_eq!(prof.demotions, 1);
        assert!(!prof.is_gpc_allowed(190));
        assert!(prof.is_gpc_allowed(184));
    }

    #[test]
    fn crash_breadcrumb_at_floor_does_not_restore_crashed_floor() {
        let mut prof = GpuProfile::new_for_gpu(&sample_gpu());
        prof.testing_domain = ClockDomain::Gpc;
        prof.testing_ndiv = 172;
        prof.status = ProfileStatus::Probing;

        assert!(prof.reconcile_crash_breadcrumb(true));
        assert_eq!(prof.gpc_min_bad_ndiv, 172);
        assert_eq!(prof.gpc_ndiv, 0);
        assert_eq!(prof.pending_restore_gpc, Some(RestoreTarget::Remove));
        assert_eq!(prof.status, ProfileStatus::Failed);
        assert!(!prof.is_gpc_allowed(172));

        let mut prof_hbm = GpuProfile::new_for_gpu(&sample_gpu());
        prof_hbm.testing_domain = ClockDomain::Hbm;
        prof_hbm.testing_ndiv = 65;
        assert!(prof_hbm.reconcile_crash_breadcrumb(true));
        assert_eq!(prof_hbm.hbm_min_bad_ndiv, 65);
        assert_eq!(prof_hbm.hbm_ndiv, 0);
        assert_eq!(prof_hbm.pending_restore_hbm, Some(RestoreTarget::Remove));
        assert_eq!(prof_hbm.status, ProfileStatus::Failed);
        assert!(!prof_hbm.is_hbm_allowed(65));
    }

    #[test]
    fn demote_hbm_and_gpc_step_down_to_floor() {
        let mut prof = GpuProfile::new_for_gpu(&sample_gpu());
        prof.hbm_ndiv = 82;
        assert_eq!(prof.demote_hbm(Some(82), None), Some(78));
        assert_eq!(prof.hbm_min_bad_ndiv, 82);
        assert_eq!(prof.demote_hbm(Some(78), Some(65)), Some(65));
        assert_eq!(prof.demote_hbm(Some(65), None), None);

        prof.gpc_ndiv = 190;
        assert_eq!(prof.demote_gpc(true), Some(184));
        assert_eq!(prof.demote_gpc(true), Some(180));
        assert_eq!(prof.demote_gpc(true), Some(172));
        assert_eq!(prof.demote_gpc(true), None);

        // If floor (172 / 65) is already blacklisted, live demotion must NOT re-apply it.
        let mut prof_bl = GpuProfile::new_for_gpu(&sample_gpu());
        prof_bl.gpc_min_bad_ndiv = 172;
        assert_eq!(prof_bl.demote_gpc(true), None);
        assert_eq!(prof_bl.gpc_ndiv, 0);

        prof_bl.hbm_min_bad_ndiv = 65;
        assert_eq!(prof_bl.demote_hbm(None, None), None);
        assert_eq!(prof_bl.hbm_ndiv, 0);
    }
}
