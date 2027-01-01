//! Which keys a set may hold, in a few bits a key: a Bloom filter.

/// The hashes of a set's keys. One it does not hold is told from them about
/// 99 times in 100 or more, without a read of the set; one it holds, never.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyFilter {
    /// A power of two of bits.
    words: Box<[u64]>,
}

impl KeyFilter {
    const PROBES: u64 = 4;
    const BITS_PER_KEY: usize = 12;

    /// The filter of these hashes, each spread over all its bits.
    pub fn of(mut keys: Vec<u64>) -> Self {
        keys.sort_unstable();
        keys.dedup();
        let bits = (keys.len() * Self::BITS_PER_KEY)
            .next_power_of_two()
            .max(64);
        let mut words = vec![0u64; bits / 64].into_boxed_slice();
        for key in keys {
            for bit in Self::bits(key, bits as u64 - 1) {
                words[(bit / 64) as usize] |= 1 << (bit % 64);
            }
        }
        Self { words }
    }

    /// The probes read the low bits and step by the high ones.
    fn bits(key: u64, mask: u64) -> impl Iterator<Item = u64> {
        let step = (key >> 32) | 1;
        (0..Self::PROBES).map(move |i| key.wrapping_add(i.wrapping_mul(step)) & mask)
    }

    /// False only when no key of the set hashes to `key`.
    #[inline]
    pub fn may_hold(&self, key: u64) -> bool {
        Self::bits(key, self.words.len() as u64 * 64 - 1)
            .all(|bit| self.words[(bit / 64) as usize] & (1 << (bit % 64)) != 0)
    }

    /// Its bytes, for [`Self::from_bytes`].
    pub fn bytes(&self) -> impl Iterator<Item = u8> + '_ {
        self.words.iter().flat_map(|word| word.to_le_bytes())
    }

    /// The filter of these bytes, or None if they are of none.
    pub fn from_bytes(bytes: &[u8]) -> Option<Self> {
        let words = bytes.len() / 8;
        if !bytes.len().is_multiple_of(8) || !words.is_power_of_two() {
            return None;
        }
        let word = |b: &[u8]| u64::from_le_bytes(b.try_into().expect("eight bytes"));
        let words = bytes.chunks_exact(8).map(word).collect();
        Some(Self { words })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn what_is_held_is_never_denied_and_little_else_is_let_by() {
        let key = |n: u64| xxhash_rust::xxh3::xxh3_64(&n.to_le_bytes());
        for held in [0u64, 1, 5, 700, 10_000] {
            let filter = KeyFilter::of((0..held).map(key).collect());
            assert!((0..held).all(|n| filter.may_hold(key(n))));
            let let_by = (held..held + 10_000).filter(|n| filter.may_hold(key(*n)));
            let let_by = let_by.count();
            assert!(let_by < 300, "{let_by} of 10,000 beside {held}");
            let bytes: Vec<u8> = filter.bytes().collect();
            assert_eq!(KeyFilter::from_bytes(&bytes), Some(filter));
        }
        assert_eq!(KeyFilter::from_bytes(&[]), None);
        assert_eq!(KeyFilter::from_bytes(&[0; 24]), None);
    }
}
