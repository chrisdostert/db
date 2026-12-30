//! A block's numbers, out of memory's way.
//!
//! A block once full goes to a file of its own, mapped back: what searches
//! read stays in memory while there is room for it, and the system takes the
//! rest when there is not, so an index larger than memory is slower to
//! search and never what ends the process. The file has no name, and goes
//! when the block does. Where there is no such file (no disk, or none left),
//! they stay in memory.

use std::ops::Deref;

use bytemuck::Pod;

/// How a search reads a block: what the system reads ahead of it.
#[derive(Clone, Copy)]
pub(super) enum Read {
    /// A few of its vectors, wherever they are.
    Apart,
    /// All of it, from its start.
    Whole,
}

pub(super) enum Filed<T> {
    Memory(Vec<T>),
    #[cfg(not(target_arch = "wasm32"))]
    File(memmap2::MmapMut),
}

impl<T> Default for Filed<T> {
    fn default() -> Self {
        Self::Memory(vec![])
    }
}

impl<T: Pod> Deref for Filed<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Memory(numbers) => numbers,
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(map) => bytemuck::cast_slice(map),
        }
    }
}

impl<T: Pod> Filed<T> {
    pub(super) fn extend(&mut self, new: &[T]) {
        self.in_memory().extend_from_slice(new);
    }

    /// Take what is after the first `len` numbers.
    pub(super) fn split_off(&mut self, len: usize) -> Vec<T> {
        self.in_memory().split_off(len)
    }

    pub(super) fn write(&mut self, at: usize, new: &[T]) {
        let to = at..at + new.len();
        match self {
            Self::Memory(numbers) => numbers[to].copy_from_slice(new),
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(map) => bytemuck::cast_slice_mut(map)[to].copy_from_slice(new),
        }
    }

    /// Them in memory again, to grow or shrink.
    fn in_memory(&mut self) -> &mut Vec<T> {
        #[cfg(not(target_arch = "wasm32"))]
        if let Self::File(_) = self {
            *self = Self::Memory(self.to_vec());
        }
        match self {
            Self::Memory(numbers) => numbers,
            #[cfg(not(target_arch = "wasm32"))]
            Self::File(_) => unreachable!("it was just read"),
        }
    }

    /// Put them on disk, there being no more to come.
    #[cfg(not(target_arch = "wasm32"))]
    pub(super) fn settle(&mut self, read: Read) {
        match self.filed(read) {
            Ok(map) => *self = Self::File(map),
            Err(e) => {
                tracing::warn!(error = %e, "An index's vectors stay in memory: no file takes them");
            }
        }
    }

    #[cfg(target_arch = "wasm32")]
    pub(super) fn settle(&mut self, _: Read) {}

    #[cfg(not(target_arch = "wasm32"))]
    fn filed(&self, read: Read) -> std::io::Result<memmap2::MmapMut> {
        use std::io::Write;
        let mut file = tempfile::tempfile()?;
        // Written, not only sized: a full disk is an error here, where a
        // mapped page it had no room for would end the process.
        file.write_all(bytemuck::cast_slice(self))?;
        // SAFETY: the file has no name, so no one else changes or cuts it.
        let map = unsafe { memmap2::MmapMut::map_mut(&file)? };
        #[cfg(unix)]
        map.advise(match read {
            Read::Apart => memmap2::Advice::Random,
            Read::Whole => memmap2::Advice::Sequential,
        })?;
        #[cfg(not(unix))]
        let _ = read;
        Ok(map)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn on_disk_they_are_as_they_were_and_can_change() {
        let mut full = Filed::<f32>::default();
        for i in 0..8 {
            full.extend(&[i as f32; 512]);
        }
        full.settle(Read::Apart);
        assert!(matches!(full, Filed::File(_)));
        assert_eq!(full.len(), 8 * 512);
        assert_eq!(full[3 * 512..][..512], [3.0; 512]);
        full.write(3 * 512, &[9.0; 512]);
        assert_eq!(full[3 * 512..][..512], [9.0; 512]);
        assert_eq!(full.split_off(7 * 512), [7.0; 512]);
        assert!(matches!(full, Filed::Memory(_)));
        assert_eq!(full[3 * 512..][..512], [9.0; 512]);
        assert_eq!(full.len(), 7 * 512);
    }
}
