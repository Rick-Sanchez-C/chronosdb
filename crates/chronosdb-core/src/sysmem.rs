//! Host physical RAM detection and adaptive cache sizing (`US-09`).

/// Default fallback cache cap (`512 MiB`) when host available memory cannot be probed.
pub const FALLBACK_AUTO_CACHE_BYTES: usize = 512 * 1024 * 1024;
/// Standard upper cap for `"auto"` `exact_prev_cache` budget (`2 GiB`) when effective RAM <= 64 GiB.
pub const MAX_AUTO_EXACT_CACHE_BYTES: usize = 2 * 1024 * 1024 * 1024;
/// Effective available RAM threshold (`64 GiB`) above which `"auto"` scales beyond `2 GiB`.
pub const HIGH_RAM_AUTO_THRESHOLD_BYTES: u64 = 64 * 1024 * 1024 * 1024;
/// High-RAM upper cap for `"auto"` `exact_prev_cache` budget (`16 GiB`).
pub const HIGH_RAM_MAX_AUTO_EXACT_CACHE_BYTES: usize = 16 * 1024 * 1024 * 1024;

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn parse_cgroup_v2_max(mem_max_str: &str) -> Option<u64> {
    let max_trimmed = mem_max_str.trim();
    if max_trimmed.is_empty() || max_trimmed == "max" {
        return None;
    }
    max_trimmed.parse::<u64>().ok()
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn parse_cgroup_v2_avail(mem_max_str: &str, mem_current_str: &str) -> Option<u64> {
    let max_bytes = parse_cgroup_v2_max(mem_max_str)?;
    let cur_bytes: u64 = mem_current_str.trim().parse().ok()?;
    Some(max_bytes.saturating_sub(cur_bytes))
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn parse_cgroup_v2_rel_path(proc_self_cgroup: &str) -> Option<&str> {
    for line in proc_self_cgroup.lines() {
        if let Some(rest) = line.strip_prefix("0::") {
            return Some(rest.trim());
        }
    }
    None
}

#[cfg_attr(not(any(target_os = "linux", test)), allow(dead_code))]
fn effective_ram_min(host_avail: Option<u64>, cgroup_avail: Option<u64>) -> Option<u64> {
    match (host_avail, cgroup_avail) {
        (Some(h), Some(c)) => Some(h.min(c)),
        (Some(h), None) => Some(h),
        (None, Some(c)) => Some(c),
        (None, None) => None,
    }
}

fn parse_local_world_size(raw: Option<&str>) -> u64 {
    raw.and_then(|s| s.trim().parse::<u64>().ok())
        .filter(|&n| n >= 1)
        .unwrap_or(1)
}

fn compute_auto_exact_cache_budget(avail_ram: Option<u64>, local_world_size: u64) -> usize {
    match avail_ram {
        Some(avail) => {
            let per_rank = avail / local_world_size.max(1);
            let cap = if per_rank > HIGH_RAM_AUTO_THRESHOLD_BYTES {
                HIGH_RAM_MAX_AUTO_EXACT_CACHE_BYTES
            } else {
                MAX_AUTO_EXACT_CACHE_BYTES
            };
            let five_pct = per_rank / 20;
            let capped = five_pct.min(cap as u64);
            usize::try_from(capped).unwrap_or(cap)
        }
        None => FALLBACK_AUTO_CACHE_BYTES,
    }
}

/// Queries currently available host/cgroup RAM in bytes (non-fatal `None` if unavailable).
#[must_use]
pub fn available_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        macos_available_ram_bytes()
    }
    #[cfg(target_os = "linux")]
    {
        linux_available_ram_bytes()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Returns the configured per-node rank count from `LOCAL_WORLD_SIZE` (minimum `1`).
#[must_use]
pub fn local_world_size() -> u64 {
    let lws_raw = std::env::var("LOCAL_WORLD_SIZE").ok();
    parse_local_world_size(lws_raw.as_deref())
}

/// Queries currently available host/cgroup RAM divided by `LOCAL_WORLD_SIZE` (non-fatal `None` if unavailable).
#[must_use]
pub fn available_ram_per_rank_bytes() -> Option<u64> {
    available_host_ram_bytes().map(|avail| avail / local_world_size())
}

/// Queries total physical/cgroup RAM in bytes (non-fatal `None` if unavailable).
#[must_use]
pub fn total_host_ram_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        macos_total_ram_bytes()
    }
    #[cfg(target_os = "linux")]
    {
        linux_total_ram_bytes()
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// Queries total physical/cgroup RAM divided by `LOCAL_WORLD_SIZE` (non-fatal `None` if unavailable).
#[must_use]
pub fn total_ram_per_rank_bytes() -> Option<u64> {
    total_host_ram_bytes().map(|total| total / local_world_size())
}

/// Computes `"auto"` delta cache budget (`5%` of per-rank effective RAM, capped at `2 GiB` or `16 GiB` on >64 GiB hosts/cgroups, `US-09`).
#[must_use]
pub fn auto_exact_cache_budget() -> usize {
    compute_auto_exact_cache_budget(available_host_ram_bytes(), local_world_size())
}

#[cfg(target_os = "macos")]
fn macos_total_ram_bytes() -> Option<u64> {
    let mut memsize: u64 = 0;
    let mut len = std::mem::size_of::<u64>();
    // SAFETY: `hw.memsize` is a NUL-terminated static sysctl name; `memsize` and `len` are valid stack targets.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&mut memsize as *mut u64).cast::<libc::c_void>(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && len == std::mem::size_of::<u64>() && memsize > 0 {
        Some(memsize)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn macos_available_ram_bytes() -> Option<u64> {
    use std::mem::{size_of, MaybeUninit};

    extern "C" {
        fn mach_port_deallocate(task: libc::mach_port_t, name: libc::mach_port_t) -> libc::c_int;
    }

    struct MachPortGuard(libc::mach_port_t);
    impl Drop for MachPortGuard {
        fn drop(&mut self) {
            // SAFETY: `self.0` is a valid Mach host send right obtained from `mach_host_self()`,
            // deallocated once via `mach_port_deallocate(mach_task_self(), self.0)`.
            #[allow(deprecated)]
            unsafe {
                mach_port_deallocate(libc::mach_task_self(), self.0);
            }
        }
    }

    #[allow(deprecated)]
    // SAFETY: `mach_host_self()` takes no pointers and returns a host port send right released by `MachPortGuard`.
    let host_guard = MachPortGuard(unsafe { libc::mach_host_self() });
    // SAFETY: `sysconf(_SC_PAGESIZE)` is a standard POSIX query with no pointer arguments.
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps <= 0 {
        return None;
    }
    let page_size = ps as u64;

    let mut vm_stat = MaybeUninit::<libc::vm_statistics64>::zeroed();
    let mut count = (size_of::<libc::vm_statistics64>() / size_of::<libc::integer_t>())
        as libc::mach_msg_type_number_t;
    // SAFETY: `vm_stat` points to valid `vm_statistics64` storage of `count` `integer_t` words.
    let rc = unsafe {
        libc::host_statistics64(
            host_guard.0,
            libc::HOST_VM_INFO64,
            vm_stat.as_mut_ptr().cast::<libc::integer_t>(),
            &mut count,
        )
    };
    if rc != libc::KERN_SUCCESS {
        return None;
    }
    // SAFETY: `host_statistics64` returned `KERN_SUCCESS` and populated `vm_stat`.
    let stat = unsafe { vm_stat.assume_init() };
    // Avoid double-counting file-backed inactive pages: `inactive_count` already includes reclaimable file cache.
    let avail_pages = u64::from(stat.free_count).saturating_add(u64::from(stat.inactive_count));
    avail_pages.checked_mul(page_size)
}

#[cfg(target_os = "linux")]
fn linux_cgroup_v2_fold<F>(mut extractor: F) -> Option<u64>
where
    F: FnMut(&std::path::Path) -> Option<u64>,
{
    use std::path::{Path, PathBuf};

    let cgroup_root = Path::new("/sys/fs/cgroup");
    if !cgroup_root.exists() {
        return None;
    }

    let mut leaf = PathBuf::from(cgroup_root);
    if let Ok(proc_cg) = std::fs::read_to_string("/proc/self/cgroup") {
        if let Some(rel) = parse_cgroup_v2_rel_path(&proc_cg) {
            let rel_trimmed = rel.trim_start_matches('/');
            if !rel_trimmed.is_empty() {
                leaf.push(rel_trimmed);
            }
        }
    }

    let mut min_val: Option<u64> = None;
    let mut cur: Option<&Path> = Some(leaf.as_path());
    while let Some(dir) = cur {
        if let Some(val) = extractor(dir) {
            min_val = Some(min_val.map_or(val, |m| m.min(val)));
        }
        if dir == cgroup_root {
            break;
        }
        cur = dir.parent();
    }
    min_val
}

#[cfg(target_os = "linux")]
fn linux_cgroup_v2_available_bytes() -> Option<u64> {
    linux_cgroup_v2_fold(|dir| {
        let max_s = std::fs::read_to_string(dir.join("memory.max")).ok()?;
        let cur_s = std::fs::read_to_string(dir.join("memory.current")).ok()?;
        parse_cgroup_v2_avail(&max_s, &cur_s)
    })
}

#[cfg(target_os = "linux")]
fn linux_cgroup_v2_max_bytes() -> Option<u64> {
    linux_cgroup_v2_fold(|dir| {
        let max_s = std::fs::read_to_string(dir.join("memory.max")).ok()?;
        parse_cgroup_v2_max(&max_s)
    })
}

#[cfg(target_os = "linux")]
fn parse_proc_meminfo_kb(key_prefix: &str) -> Option<u64> {
    std::fs::read_to_string("/proc/meminfo")
        .ok()
        .and_then(|meminfo| {
            meminfo.lines().find_map(|line| {
                let rest = line.strip_prefix(key_prefix)?;
                let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
                kb.checked_mul(1024)
            })
        })
}

#[cfg(target_os = "linux")]
fn linux_available_ram_bytes() -> Option<u64> {
    let host_avail = parse_proc_meminfo_kb("MemAvailable:");
    let cg_avail = linux_cgroup_v2_available_bytes();
    effective_ram_min(host_avail, cg_avail)
}

#[cfg(target_os = "linux")]
fn linux_total_ram_bytes() -> Option<u64> {
    let host_total = parse_proc_meminfo_kb("MemTotal:");
    let cg_max = linux_cgroup_v2_max_bytes();
    effective_ram_min(host_total, cg_max)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_ram_probe_and_auto_budget_are_bounded() {
        let budget = auto_exact_cache_budget();
        assert!(budget <= HIGH_RAM_MAX_AUTO_EXACT_CACHE_BYTES);
        #[cfg(any(target_os = "macos", target_os = "linux"))]
        {
            let avail = available_host_ram_bytes().expect("host RAM probe should succeed");
            let total = total_host_ram_bytes().expect("total host RAM probe should succeed");
            assert!(avail > 0);
            assert!(total >= avail);
            let lws = local_world_size();
            let expected = compute_auto_exact_cache_budget(Some(avail), lws);
            assert_eq!(budget, expected);
            assert_eq!(available_ram_per_rank_bytes(), Some(avail / lws));
            assert_eq!(total_ram_per_rank_bytes(), Some(total / lws));
        }
    }

    #[test]
    fn cgroup_v2_parsing_and_effective_min() {
        assert_eq!(parse_cgroup_v2_avail("max\n", "1234\n"), None);
        assert_eq!(parse_cgroup_v2_avail("", "1234"), None);
        assert_eq!(parse_cgroup_v2_avail("bad", "1234"), None);
        assert_eq!(
            parse_cgroup_v2_avail("10737418240\n", "2147483648\n"),
            Some(8_589_934_592)
        );
        assert_eq!(parse_cgroup_v2_avail("100", "250"), Some(0));

        assert_eq!(
            parse_cgroup_v2_rel_path("0::/user.slice/pod-123\n"),
            Some("/user.slice/pod-123")
        );
        assert_eq!(parse_cgroup_v2_rel_path("1:cpu:/\n0::/\n"), Some("/"));
        assert_eq!(parse_cgroup_v2_rel_path("1:cpu:/foo\n"), None);

        assert_eq!(effective_ram_min(Some(100), Some(40)), Some(40));
        assert_eq!(effective_ram_min(Some(40), Some(100)), Some(40));
        assert_eq!(effective_ram_min(Some(40), None), Some(40));
        assert_eq!(effective_ram_min(None, Some(60)), Some(60));
        assert_eq!(effective_ram_min(None, None), None);
    }

    #[test]
    fn auto_budget_scales_with_high_ram_and_local_world_size() {
        assert_eq!(parse_local_world_size(None), 1);
        assert_eq!(parse_local_world_size(Some("0")), 1);
        assert_eq!(parse_local_world_size(Some("-2")), 1);
        assert_eq!(parse_local_world_size(Some("8")), 8);

        assert_eq!(
            compute_auto_exact_cache_budget(None, 1),
            FALLBACK_AUTO_CACHE_BYTES
        );

        let gib = 1024 * 1024 * 1024u64;
        // 32 GiB -> 5% = 1.6 GiB (<= 2 GiB cap)
        assert_eq!(
            compute_auto_exact_cache_budget(Some(32 * gib), 1),
            (32 * gib / 20) as usize
        );
        // 64 GiB -> at threshold -> capped at 2 GiB
        assert_eq!(
            compute_auto_exact_cache_budget(Some(64 * gib), 1),
            MAX_AUTO_EXACT_CACHE_BYTES
        );
        // 128 GiB -> >64 GiB -> 5% = 6.4 GiB (high-RAM cap 16 GiB)
        assert_eq!(
            compute_auto_exact_cache_budget(Some(128 * gib), 1),
            (128 * gib / 20) as usize
        );
        // 512 GiB -> >64 GiB -> capped at 16 GiB
        assert_eq!(
            compute_auto_exact_cache_budget(Some(512 * gib), 1),
            HIGH_RAM_MAX_AUTO_EXACT_CACHE_BYTES
        );
        // Multi-rank: 256 GiB across 8 ranks -> 32 GiB/rank -> 5% = 1.6 GiB
        assert_eq!(
            compute_auto_exact_cache_budget(Some(256 * gib), 8),
            (32 * gib / 20) as usize
        );
        // Multi-rank on 1 TiB host across 8 ranks -> 128 GiB/rank -> 6.4 GiB
        assert_eq!(
            compute_auto_exact_cache_budget(Some(1024 * gib), 8),
            (128 * gib / 20) as usize
        );
    }
}
