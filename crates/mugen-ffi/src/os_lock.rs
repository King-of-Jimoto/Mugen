//! Zero-dependency OS kernel advisory file lock (`flock` on Unix, `LockFileEx` on Windows).
//!
//! Because lock ownership is bound to the open OS file description:
//! 1. The kernel automatically releases the lock if the process terminates via `Ctrl+C` (`SIGINT`),
//!    `SIGKILL`, or panic, without unlinking `.mugen_session.lock` (`D38`).
//! 2. Existing lock files are opened read-only (`File::open`) because both Unix `flock(LOCK_EX)` and
//!    Windows `LockFileEx(LOCKFILE_EXCLUSIVE_LOCK)` operate on `GENERIC_READ` / `O_RDONLY` handles,
//!    preventing cross-user (`sudo mugen inspect` -> owner `mugen gc`) permission lockouts (`D43`).

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;
use std::thread;
use std::time::Duration;

#[derive(Debug)]
pub enum LockAcquireError {
    ReadOnlyOrPermissionDenied(io::Error),
    TimedOut,
    Io(io::Error),
}

pub struct OsFileLock {
    file: File,
}

#[cfg(unix)]
mod sys {
    use std::fs::File;
    use std::io;
    use std::os::unix::io::AsRawFd;

    const LOCK_EX: i32 = 2;
    const LOCK_NB: i32 = 4;
    const LOCK_UN: i32 = 8;

    extern "C" {
        fn flock(fd: i32, operation: i32) -> i32;
    }

    pub fn try_lock_exclusive(file: &File) -> io::Result<bool> {
        let rc = unsafe { flock(file.as_raw_fd(), LOCK_EX | LOCK_NB) };
        if rc == 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        if err.kind() == io::ErrorKind::WouldBlock
            || err.raw_os_error() == Some(11)
            || err.raw_os_error() == Some(35)
        {
            Ok(false)
        } else {
            Err(err)
        }
    }

    pub fn unlock(file: &File) {
        let _ = unsafe { flock(file.as_raw_fd(), LOCK_UN) };
    }
}

#[cfg(windows)]
mod sys {
    use std::fs::File;
    use std::io;
    use std::os::windows::io::AsRawHandle;

    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
    const LOCKFILE_FAIL_IMMEDIATELY: u32 = 0x0000_0001;
    const ERROR_LOCK_VIOLATION: i32 = 33;

    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut core::ffi::c_void,
    }

    extern "system" {
        fn LockFileEx(
            h_file: *mut core::ffi::c_void,
            dw_flags: u32,
            dw_reserved: u32,
            n_number_of_bytes_to_lock_low: u32,
            n_number_of_bytes_to_lock_high: u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;

        fn UnlockFileEx(
            h_file: *mut core::ffi::c_void,
            dw_reserved: u32,
            n_number_of_bytes_to_unlock_low: u32,
            n_number_of_bytes_to_unlock_high: u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
    }

    pub fn try_lock_exclusive(file: &File) -> io::Result<bool> {
        let mut ov = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            h_event: core::ptr::null_mut(),
        };
        let ok = unsafe {
            LockFileEx(
                file.as_raw_handle(),
                LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY,
                0,
                1,
                0,
                &mut ov,
            )
        };
        if ok != 0 {
            return Ok(true);
        }
        let err = io::Error::last_os_error();
        if err.raw_os_error() == Some(ERROR_LOCK_VIOLATION)
            || err.kind() == io::ErrorKind::WouldBlock
        {
            Ok(false)
        } else {
            Err(err)
        }
    }

    pub fn unlock(file: &File) {
        let mut ov = Overlapped {
            internal: 0,
            internal_high: 0,
            offset: 0,
            offset_high: 0,
            h_event: core::ptr::null_mut(),
        };
        let _ = unsafe { UnlockFileEx(file.as_raw_handle(), 0, 1, 0, &mut ov) };
    }
}

#[cfg(not(any(unix, windows)))]
mod sys {
    use std::fs::File;
    use std::io;

    pub fn try_lock_exclusive(_file: &File) -> io::Result<bool> {
        Ok(true)
    }

    pub fn unlock(_file: &File) {}
}

fn is_readonly_or_perm_error(err: &io::Error) -> bool {
    if err.kind() == io::ErrorKind::PermissionDenied {
        return true;
    }
    #[cfg(unix)]
    {
        // EROFS (Read-only file system) = 30 on Linux/macOS; on Windows 30 is ERROR_READ_FAULT.
        err.raw_os_error() == Some(30)
    }
    #[cfg(not(unix))]
    {
        false
    }
}

fn open_or_create_lock_target(lock_path: &Path) -> Result<File, LockAcquireError> {
    // 1. Prefer read-only open if the fixed lock sentinel already exists (`D43`):
    //    allows non-admin session owners to lock a `0644` file created earlier by `sudo mugen inspect`.
    match File::open(lock_path) {
        Ok(file) => return Ok(file),
        Err(e) if e.kind() == io::ErrorKind::NotFound => {}
        Err(e) if is_readonly_or_perm_error(&e) => {
            return Err(LockAcquireError::ReadOnlyOrPermissionDenied(e));
        }
        Err(e) => return Err(LockAcquireError::Io(e)),
    }

    // 2. Atomically create the 0-byte sentinel (`create_new(true)` avoids following symlinks);
    //    if another process created it concurrently, open read-only.
    let mut opts = OpenOptions::new();
    opts.read(true).write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o666);
    }
    match opts.open(lock_path) {
        Ok(file) => {
            #[cfg(unix)]
            {
                use std::fs;
                use std::os::unix::fs::PermissionsExt;
                // Ensure empty sentinel remains readable across admin/service accounts regardless of umask (`D43`)
                let _ = fs::set_permissions(lock_path, fs::Permissions::from_mode(0o666));
            }
            Ok(file)
        }
        Err(e) if e.kind() == io::ErrorKind::AlreadyExists => File::open(lock_path).map_err(|e2| {
            if is_readonly_or_perm_error(&e2) {
                LockAcquireError::ReadOnlyOrPermissionDenied(e2)
            } else {
                LockAcquireError::Io(e2)
            }
        }),
        Err(e) if is_readonly_or_perm_error(&e) => {
            Err(LockAcquireError::ReadOnlyOrPermissionDenied(e))
        }
        Err(e) => Err(LockAcquireError::Io(e)),
    }
}

impl OsFileLock {
    /// Opens (creating if needed) `lock_path` and acquires an OS-managed exclusive advisory lock,
    /// retrying up to `max_attempts * retry_sleep` on contention.
    ///
    /// Never unlinks `lock_path`, avoiding inode race conditions and stale lock files after `SIGINT`/`SIGKILL`.
    pub fn acquire_with_timeout(
        lock_path: &Path,
        max_attempts: u32,
        retry_sleep: Duration,
    ) -> Result<Self, LockAcquireError> {
        let file = open_or_create_lock_target(lock_path)?;

        let attempts = max_attempts.max(1);
        for attempt in 0..attempts {
            match sys::try_lock_exclusive(&file) {
                Ok(true) => return Ok(Self { file }),
                Ok(false) => {
                    if attempt + 1 < attempts {
                        thread::sleep(retry_sleep);
                    }
                }
                Err(e) => return Err(LockAcquireError::Io(e)),
            }
        }
        Err(LockAcquireError::TimedOut)
    }
}

impl Drop for OsFileLock {
    fn drop(&mut self) {
        sys::unlock(&self.file);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn os_file_lock_works_on_readonly_sentinel_and_blocks_contenders() {
        let path = std::env::temp_dir().join(format!("mugen_os_lock_test_{}", std::process::id()));
        let _ = fs::remove_file(&path);

        let guard1 = OsFileLock::acquire_with_timeout(&path, 2, Duration::from_millis(5)).unwrap();
        assert!(matches!(
            OsFileLock::acquire_with_timeout(&path, 2, Duration::from_millis(5)),
            Err(LockAcquireError::TimedOut)
        ));
        drop(guard1);

        // Devin D43: Make lock file read-only (0444, simulating root-owned 0644 where user lacks write access)
        // -> exclusive OS lock still succeeds!
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&path, fs::Permissions::from_mode(0o444)).unwrap();
        }
        let guard2 = OsFileLock::acquire_with_timeout(&path, 2, Duration::from_millis(5)).unwrap();
        assert!(matches!(
            OsFileLock::acquire_with_timeout(&path, 2, Duration::from_millis(5)),
            Err(LockAcquireError::TimedOut)
        ));
        drop(guard2);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o644));
        }
        let _ = fs::remove_file(&path);
    }
}
