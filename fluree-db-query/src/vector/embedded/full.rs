//! A block's vectors in full, out of memory's way.
//!
//! A search reads every vector's codes and only a few vectors in full, so a
//! block once full of them goes to a file of its own, mapped back: what
//! searches read stays in memory while there is room for it, and the system
//! takes the rest when there is not. The file has no name, and goes when the
//! block does. Where there is no such file (no disk, or none left), they stay
//! in memory.

use std::ops::Deref;

pub(super) enum Full {
    Memory(Vec<f32>),
    #[cfg(not(target_arch = "wasm32"))]
    File(memmap2::MmapMut),
}

impl Default for Full {
    fn default() -> Self {
        Self::Memory(vec![])
    }
}

impl Deref for Full {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        match self {
            Self::Memory(vectors) => vectors,
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(map) => bytemuck::cast_slice(map),
        }
    }
}

impl Full {
    pub(super) fn extend(&mut self, vector: &[f32]) {
        self.in_memory().extend_from_slice(vector);
    }

    /// Take what is after the first `len` numbers.
    pub(super) fn split_off(&mut self, len: usize) -> Vec<f32> {
        self.in_memory().split_off(len)
    }

    pub(super) fn write(&mut self, at: usize, vector: &[f32]) {
        let to = at..at + vector.len();
        match self {
            Self::Memory(vectors) => vectors[to].copy_from_slice(vector),
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(map) => bytemuck::cast_slice_mut(map)[to].copy_from_slice(vector),
        }
    }

    /// Its vectors in memory again, to grow or shrink.
    fn in_memory(&mut self) -> &mut Vec<f32> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Self::File(_) = self {
            *self = Self::Memory(self.to_vec());
        }
        match self {
            Self::Memory(vectors) => vectors,
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(_) => unreachable!("it was just read"),
        }
    }

    /// Put them on disk, there being no more to come.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn settle(&mut self) {
        match self.filed() {
            Ok(map) => *self = Self::File(map),
            Err(e) => {
                tracing::warn!(error = %e, "Vectors stay in memory: no file takes them");
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) fn settle(&mut self) {}

    #[cfg(not(target_arch = "wasm32"))]
    fn filed(&self) -> std::io::Result<memmap2::MmapMut> {
        use std::io::Write;
        let mut file = tempfile::tempfile()?;
        // Written, not only sized: a full disk is an error here, where a
        // mapped page it had no room for would end the process.
        file.write_all(bytemuck::cast_slice(self))?;
        // SAFETY: the file has no name, so no one else changes or cuts it.
        let map = unsafe { memmap2::MmapMut::map_mut(&file)? };
        #[cfg(unix)]
        map.advise(memmap2::Advice::Random)?;
        Ok(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn on_disk_they_are_as_they_were_and_can_change() {
        let mut full = Full::default();
        for i in 0..8 {
            full.extend(&[i as f32; 512]);
        }
        full.settle();
        assert!(matches!(full, Full::File(_)));
        assert_eq!(full.len(), 8 * 512);
        assert_eq!(full[3 * 512..][..512], [3.0; 512]);
        full.write(3 * 512, &[9.0; 512]);
        assert_eq!(full[3 * 512..][..512], [9.0; 512]);
        assert_eq!(full.split_off(7 * 512), [7.0; 512]);
        assert!(matches!(full, Full::Memory(_)));
        assert_eq!(full[3 * 512..][..512], [9.0; 512]);
        assert_eq!(full.len(), 7 * 512);
    }
}
