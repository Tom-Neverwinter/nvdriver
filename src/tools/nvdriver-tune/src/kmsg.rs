//! Kernel ring-buffer (`/dev/kmsg`) parser and non-blocking tailer for `nvidia_rs` fault events.

use std::fs::{File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::OpenOptionsExt;

use crate::gpu::normalize_bdf;

const O_NONBLOCK: i32 = 0x800;

/// Hardware stability fault parsed from `/dev/kmsg`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FaultKind {
    /// SM graphics/register-file exception (`Xid 13`, or `Xid 48` with PGRAPH `ExDetail`).
    SmFault { xid: u32 },
    /// DRAM / HBM ECC or page-retirement Xid (`48` without SM detail, `63`, `64`, `94`, `95`).
    HbmEccXid { xid: u32 },
    /// In-driver GV100 HBM2 adaptive ECC backoff (`NDIV from -> to`).
    HbmAdaptiveBackoff { from_ndiv: u16, to_ndiv: u16 },
    /// HBM PLL failed to lock or read back at `ndiv`.
    HbmLockFailed { ndiv: u16 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FaultEvent {
    /// PCI BDF when present in the log line (e.g. `NVRM: Xid (PCI:...)`).
    pub bdf: Option<String>,
    /// Driver `nv_rs_pci_gpu_id` (`(domain << 16) | (bus << 8) | dev`) when logged as `GPU:0x...`.
    pub gpu_id: Option<u32>,
    pub kind: FaultKind,
}

fn classify_xid(after: &str) -> Option<FaultKind> {
    let xid_str = after
        .trim()
        .split(|c: char| !c.is_ascii_digit())
        .next()
        .unwrap_or("");
    let xid: u32 = xid_str.parse().ok()?;
    match xid {
        13 => Some(FaultKind::SmFault { xid }),
        48 => {
            // `rmapi_node.c` logs SM ECC Xid 48 with `ExDetail` or `PGRAPH`;
            // framebuffer DBE Xid 48 logs without those tokens.
            if after.contains("ExDetail") || after.contains("PGRAPH") {
                Some(FaultKind::SmFault { xid })
            } else {
                Some(FaultKind::HbmEccXid { xid })
            }
        }
        63 | 64 | 94 | 95 => Some(FaultKind::HbmEccXid { xid }),
        _ => None,
    }
}

fn extract_optional_pci_bdf(msg: &str) -> Option<String> {
    if let Some(rest) = msg.split("PCI:").nth(1) {
        let token = rest
            .split(|c: char| !(c.is_ascii_hexdigit() || c == ':' || c == '.'))
            .next()
            .unwrap_or("");
        if let Some(bdf) = normalize_bdf(token) {
            return Some(bdf);
        }
    }
    for token in msg.split_whitespace() {
        let trimmed = token.trim_matches(|c: char| matches!(c, '(' | ')' | '[' | ']' | ',' | ':'));
        if trimmed.matches(':').count() == 2 && trimmed.contains('.') {
            if let Some(bdf) = normalize_bdf(trimmed) {
                return Some(bdf);
            }
        }
    }
    None
}

/// Parses a single `/dev/kmsg` record (or plain dmesg line) into a [`FaultEvent`] if relevant.
pub fn parse_kmsg_line(raw: &str) -> Option<FaultEvent> {
    // `/dev/kmsg` format: `<prio>,<seq>,<ts_us>,<flags>;<message>\n`
    let msg = match raw.split_once(';') {
        Some((hdr, body)) if hdr.contains(',') => body.trim(),
        _ => raw.trim(),
    };

    if let Some(rest) = msg.split("NVRM: Xid (PCI:").nth(1) {
        let (bdf_raw, after) = rest.split_once("):")?;
        let bdf = normalize_bdf(bdf_raw)?;
        let kind = classify_xid(after)?;
        return Some(FaultEvent {
            bdf: Some(bdf),
            gpu_id: None,
            kind,
        });
    }

    if let Some(rest) = msg.split("NVRM: Xid (GPU:").nth(1) {
        let (id_raw, after) = rest.split_once("):")?;
        let hex = id_raw
            .trim()
            .strip_prefix("0x")
            .or_else(|| id_raw.trim().strip_prefix("0X"))
            .unwrap_or(id_raw.trim());
        let gpu_id = u32::from_str_radix(hex, 16).ok()?;
        let kind = classify_xid(after)?;
        return Some(FaultEvent {
            bdf: None,
            gpu_id: Some(gpu_id),
            kind,
        });
    }

    if msg.contains("nvidia_rs:") && msg.contains("GV100 HBM2 adaptive backoff:") {
        // Format from `gpu_owner.c`: `... (NDIV 82 -> 78, locked in ...)`
        if let Some(ndiv_part) = msg.split("NDIV ").nth(1) {
            let mut nums = ndiv_part.split("->");
            let from_s = nums.next()?.trim();
            let to_s = nums
                .next()?
                .trim()
                .split(|c: char| !c.is_ascii_digit())
                .next()?;
            let from_ndiv: u16 = from_s.parse().ok()?;
            let to_ndiv: u16 = to_s.parse().ok()?;
            return Some(FaultEvent {
                bdf: extract_optional_pci_bdf(msg),
                gpu_id: None,
                kind: FaultKind::HbmAdaptiveBackoff { from_ndiv, to_ndiv },
            });
        }
    }

    if msg.contains("nvidia_rs:")
        && msg.contains("GV100 HBM2 clock: v100_hbm_ndiv=")
        && msg.contains("did not lock or read back")
    {
        if let Some(after) = msg.split("v100_hbm_ndiv=").nth(1) {
            let num = after
                .split(|c: char| !c.is_ascii_digit())
                .next()
                .unwrap_or("");
            if let Ok(ndiv) = num.parse::<u16>() {
                return Some(FaultEvent {
                    bdf: extract_optional_pci_bdf(msg),
                    gpu_id: None,
                    kind: FaultKind::HbmLockFailed { ndiv },
                });
            }
        }
    }

    None
}

/// Non-blocking `/dev/kmsg` tailer positioned at `SEEK_END` when opened.
pub struct KmsgTail {
    file: File,
}

impl KmsgTail {
    pub fn open_at_end() -> io::Result<Self> {
        let mut file = OpenOptions::new()
            .read(true)
            .custom_flags(O_NONBLOCK)
            .open("/dev/kmsg")?;
        let _ = file.seek(SeekFrom::End(0));
        Ok(Self { file })
    }

    /// Drains all currently queued `/dev/kmsg` records without blocking.
    pub fn drain_events(&mut self) -> Vec<FaultEvent> {
        let mut events = Vec::new();
        let mut buf = [0u8; 4096];
        for _ in 0..256 {
            match self.file.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if let Ok(line) = std::str::from_utf8(&buf[..n]) {
                        if let Some(ev) = parse_kmsg_line(line) {
                            events.push(ev);
                        }
                    }
                }
                Err(e) if e.kind() == io::ErrorKind::WouldBlock => break,
                Err(e) if e.raw_os_error() == Some(32) => {
                    // EPIPE: ring buffer wrapped; kernel automatically advances cursor on next read.
                    continue;
                }
                Err(_) => break,
            }
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_sm_ecc_xid48_and_xid13() {
        let line48 = "3,1204,144052000,-;NVRM: Xid (PCI:0000:81:00.0): 48, pid=123, name=llama-server, Channel 00000001, TSG 1, ExDetail 0x100020 warp_esr=0x0";
        assert_eq!(
            parse_kmsg_line(line48),
            Some(FaultEvent {
                bdf: Some("0000:81:00.0".into()),
                gpu_id: None,
                kind: FaultKind::SmFault { xid: 48 },
            })
        );

        let line13 = "3,1205,144052001,-;NVRM: Xid (PCI:0000:b3:00.0): 13, PGRAPH fatal exception without valid FECS_CURRENT_CTX (ex=0x1)";
        assert_eq!(
            parse_kmsg_line(line13),
            Some(FaultEvent {
                bdf: Some("0000:b3:00.0".into()),
                gpu_id: None,
                kind: FaultKind::SmFault { xid: 13 },
            })
        );
    }

    #[test]
    fn parses_hbm_ecc_and_adaptive_backoff() {
        let line63 = "3,99,5000,-;NVRM: Xid (PCI:0000:01:00.0): 63, Row remapping event";
        assert_eq!(
            parse_kmsg_line(line63),
            Some(FaultEvent {
                bdf: Some("0000:01:00.0".into()),
                gpu_id: None,
                kind: FaultKind::HbmEccXid { xid: 63 },
            })
        );

        let line48_gpu = "3,99,5000,-;NVRM: Xid (GPU:0x00008100): 48, An uncorrectable double bit error (DBE) has been detected on GPU in the framebuffer (delta=1 total_dbe=1 total_sbe=0 hbm_ndiv=82)";
        assert_eq!(
            parse_kmsg_line(line48_gpu),
            Some(FaultEvent {
                bdf: None,
                gpu_id: Some(0x0000_8100),
                kind: FaultKind::HbmEccXid { xid: 48 },
            })
        );

        let backoff = "4,100,5001,-;nvidia_rs: GV100 HBM2 adaptive backoff: 1107.0 MHz -> 1053.0 MHz (NDIV 82 -> 78, locked in 42 us, reason: ecc-sbe)";
        assert_eq!(
            parse_kmsg_line(backoff),
            Some(FaultEvent {
                bdf: None,
                gpu_id: None,
                kind: FaultKind::HbmAdaptiveBackoff {
                    from_ndiv: 82,
                    to_ndiv: 78,
                },
            })
        );

        let backoff_with_bdf = "4,100,5001,-;nvidia_rs: 0000:81:00.0 GV100 HBM2 adaptive backoff: 1107.0 MHz -> 1053.0 MHz (NDIV 82 -> 78, locked in 42 us, reason: ecc-sbe)";
        assert_eq!(
            parse_kmsg_line(backoff_with_bdf),
            Some(FaultEvent {
                bdf: Some("0000:81:00.0".into()),
                gpu_id: None,
                kind: FaultKind::HbmAdaptiveBackoff {
                    from_ndiv: 82,
                    to_ndiv: 78,
                },
            })
        );

        let lock_fail = "4,101,5002,-;nvidia_rs: GV100 HBM2 clock: v100_hbm_ndiv=82 did not lock or read back; rolled back to 877.5 MHz";
        assert_eq!(
            parse_kmsg_line(lock_fail),
            Some(FaultEvent {
                bdf: None,
                gpu_id: None,
                kind: FaultKind::HbmLockFailed { ndiv: 82 },
            })
        );
    }
}
