use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
static NEXT: AtomicU64 = AtomicU64::new(0);
pub struct Temp(PathBuf);
impl Temp {
    pub fn new() -> Self {
        Self(std::env::temp_dir().join(format!(
            "ltm-test-{}-{}-{}.ltm",
            std::process::id(),
            long_term_memory::unix_now().unwrap(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        )))
    }
    pub fn path(&self) -> &Path {
        &self.0
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}
