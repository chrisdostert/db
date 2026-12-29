//! Dictionary tree branch format.
//!
//! A branch is a single-level index mapping key ranges to leaf CAS addresses.
//! Supports both fixed-width (u64 ID) and variable-length (byte string) keys.
//!
//! ## Binary layout
//!
//! ```text
//! [magic: 4B "DTB1"]
//! [leaf_count: u32]
//! [offset_table: u32 × leaf_count]  // byte offset of each leaf entry
//! [leaf entries...]
//!   entry :=
//!     [first_key_len: u32] [first_key_bytes]
//!     [last_key_len: u32]  [last_key_bytes]
//!     [entry_count: u32]
//!     [address_len: u16]   [address_bytes]
//! ```
//!
//! Leaf entries are sorted by their key range. Binary search on `first_key`
//! finds the correct leaf for any lookup key.
//!
//! ## Layers
//!
//! A tree written to in small parts holds its leaves in *layers*, the oldest
//! and largest first: each is sorted, and holds keys no other layer does, but
//! their ranges overlap. New keys spread over a whole tree then cost a small
//! layer of their own, not every leaf they fall in; layers are merged as
//! they come near one size (`incremental::update_reverse_tree_into`), so a
//! tree has few. A lookup tries the leaf of each layer the key falls in.
//! `leaves` lists them one layer after the other, and a branch of more than
//! one says where each after the first begins, before the rest of it:
//!
//! ```text
//! [magic: 4B "DTB3"] [start_count: u32] [starts: u32 × start_count] [a DTB1 or DTB2 branch]
//! ```
//!
//! A tree whose keys are not its values (see [`KeyScheme`]) has a `DTB2`
//! branch, whose header adds the scheme and the groups it keys by value
//! before the offset table:
//!
//! ```text
//! [magic: 4B "DTB2"] [leaf_count: u32]
//! [scheme: u8 = 2] [prefix_len: u8] [cap: u16]
//! [raw_group_count: u32]
//! [raw groups...]  // sorted by prefix
//!   group := [flags: u8 (bit 0: also holds hashed values)] [prefix: prefix_len bytes]
//! ```
//!
//! Scheme 2 is [`KeyScheme::PrefixHash`]; other scheme bytes are refused.
//! A raw tree's branch is `DTB1`.

use std::io;

use super::key_scheme::{KeyRules, KeyScheme, RawGroup, RawGroups};

/// Magic bytes for a dictionary tree branch.
pub const BRANCH_MAGIC: [u8; 4] = *b"DTB1";

/// Magic bytes for a branch that records its tree's key scheme.
pub const SCHEMED_BRANCH_MAGIC: [u8; 4] = *b"DTB2";

/// Magic bytes for a branch of more than one layer.
pub const LAYERED_BRANCH_MAGIC: [u8; 4] = *b"DTB3";

/// Whether `bytes` are a branch, of any of its formats.
pub fn is_branch(bytes: &[u8]) -> bool {
    [BRANCH_MAGIC, SCHEMED_BRANCH_MAGIC, LAYERED_BRANCH_MAGIC]
        .iter()
        .any(|magic| bytes.starts_with(magic))
}

/// Header size: magic (4) + leaf_count (4).
const HEADER_SIZE: usize = 8;

/// `DTB2` header: magic (4) + leaf_count (4) + scheme (1) + prefix_len (1) +
/// cap (2) + raw_group_count (4), before the raw groups.
const SCHEMED_HEADER_SIZE: usize = 16;

const SCHEME_PREFIX_HASH: u8 = 2;

const RAW_GROUP_HASHED: u8 = 1;

/// A single leaf descriptor within a branch.
#[derive(Debug, Clone)]
pub struct BranchLeafEntry {
    /// First key in this leaf (inclusive lower bound).
    pub first_key: Vec<u8>,
    /// Last key in this leaf (inclusive upper bound).
    pub last_key: Vec<u8>,
    /// Number of entries in this leaf.
    pub entry_count: u32,
    /// CAS address of the leaf file.
    pub address: String,
}

/// Decoded dictionary tree branch.
#[derive(Debug, Clone, Default)]
pub struct DictBranch {
    pub leaves: Vec<BranchLeafEntry>,
    /// How the tree's keys are made from its values.
    pub key_scheme: KeyScheme,
    /// The groups a [`KeyScheme::PrefixHash`] tree keys by value.
    pub raw_groups: RawGroups,
    /// Where in `leaves` each layer after the first begins, in order.
    pub layer_starts: Vec<usize>,
}

impl DictBranch {
    /// Encode branch to binary format for CAS storage.
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::new();
        if !self.layer_starts.is_empty() {
            buf.extend_from_slice(&LAYERED_BRANCH_MAGIC);
            buf.extend_from_slice(&(self.layer_starts.len() as u32).to_le_bytes());
            for &start in &self.layer_starts {
                buf.extend_from_slice(&(start as u32).to_le_bytes());
            }
        }
        self.encode_leaves(&mut buf);
        buf
    }

    /// The branch but for its layers: every leaf, as one `DTB1` or `DTB2`.
    fn encode_leaves(&self, buf: &mut Vec<u8>) {
        let leaf_count = self.leaves.len() as u32;
        let offset_table_size = self.leaves.len() * 4;

        // Pre-compute total size
        let entries_size: usize = self
            .leaves
            .iter()
            .map(|l| {
                4 + l.first_key.len()    // first_key_len + bytes
            + 4 + l.last_key.len()   // last_key_len + bytes
            + 4                      // entry_count
            + 2 + l.address.len() // address_len + bytes
            })
            .sum();

        let header_size = match self.key_scheme {
            KeyScheme::Raw => HEADER_SIZE,
            KeyScheme::PrefixHash { prefix_len, .. } => {
                SCHEMED_HEADER_SIZE + self.raw_groups.len() * (1 + prefix_len as usize)
            }
        };
        let total = header_size + offset_table_size + entries_size;
        buf.reserve(total);
        let from = buf.len();

        // Header
        match self.key_scheme {
            KeyScheme::Raw => {
                buf.extend_from_slice(&BRANCH_MAGIC);
                buf.extend_from_slice(&leaf_count.to_le_bytes());
            }
            KeyScheme::PrefixHash { prefix_len, cap } => {
                buf.extend_from_slice(&SCHEMED_BRANCH_MAGIC);
                buf.extend_from_slice(&leaf_count.to_le_bytes());
                buf.extend_from_slice(&[SCHEME_PREFIX_HASH, prefix_len]);
                buf.extend_from_slice(&cap.to_le_bytes());
                buf.extend_from_slice(&(self.raw_groups.len() as u32).to_le_bytes());
                for group in self.raw_groups.iter() {
                    debug_assert_eq!(group.prefix.len(), prefix_len as usize);
                    buf.push(if group.hashed { RAW_GROUP_HASHED } else { 0 });
                    buf.extend_from_slice(&group.prefix);
                }
            }
        }

        // Offset table
        let mut offset: u32 = 0;
        for l in &self.leaves {
            buf.extend_from_slice(&offset.to_le_bytes());
            let entry_size = 4 + l.first_key.len() + 4 + l.last_key.len() + 4 + 2 + l.address.len();
            offset += entry_size as u32;
        }

        // Leaf entries
        for l in &self.leaves {
            buf.extend_from_slice(&(l.first_key.len() as u32).to_le_bytes());
            buf.extend_from_slice(&l.first_key);
            buf.extend_from_slice(&(l.last_key.len() as u32).to_le_bytes());
            buf.extend_from_slice(&l.last_key);
            buf.extend_from_slice(&l.entry_count.to_le_bytes());
            buf.extend_from_slice(&(l.address.len() as u16).to_le_bytes());
            buf.extend_from_slice(l.address.as_bytes());
        }

        debug_assert_eq!(buf.len() - from, total);
    }

    /// Decode branch from binary format.
    pub fn decode(data: &[u8]) -> io::Result<Self> {
        if data.get(..4) != Some(&LAYERED_BRANCH_MAGIC) {
            return Self::decode_leaves(data);
        }
        let invalid = |message: &str| io::Error::new(io::ErrorKind::InvalidData, message);
        let count = data
            .get(4..8)
            .map(|n| u32::from_le_bytes(n.try_into().unwrap()) as usize)
            .ok_or_else(|| invalid("dict branch: too small for its layers"))?;
        let end = count
            .checked_mul(4)
            .and_then(|n| n.checked_add(8))
            .filter(|&end| end <= data.len())
            .ok_or_else(|| invalid("dict branch: truncated layers"))?;
        let mut branch = Self::decode_leaves(&data[end..])?;
        branch.layer_starts = data[8..end]
            .chunks_exact(4)
            .map(|n| u32::from_le_bytes(n.try_into().unwrap()) as usize)
            .collect();
        let mut last = 0;
        for &start in &branch.layer_starts {
            if start <= last || start >= branch.leaves.len() {
                return Err(invalid("dict branch: a layer holds no leaf"));
            }
            last = start;
        }
        Ok(branch)
    }

    fn decode_leaves(data: &[u8]) -> io::Result<Self> {
        if data.len() < HEADER_SIZE {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "dict branch: too small for header",
            ));
        }
        let invalid = |message: String| io::Error::new(io::ErrorKind::InvalidData, message);
        let (key_scheme, raw_groups, offset_table_start) = if data[0..4] == BRANCH_MAGIC {
            (KeyScheme::Raw, RawGroups::default(), HEADER_SIZE)
        } else if data[0..4] == SCHEMED_BRANCH_MAGIC {
            if data.len() < SCHEMED_HEADER_SIZE {
                return Err(invalid("dict branch: too small for header".into()));
            }
            match data[8] {
                SCHEME_PREFIX_HASH => {}
                other => return Err(invalid(format!("dict branch: unknown key scheme {other}"))),
            }
            let prefix_len = data[9];
            let cap = u16::from_le_bytes([data[10], data[11]]);
            let count = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
            let group_len = 1 + prefix_len as usize;
            let end = count
                .checked_mul(group_len)
                .and_then(|n| n.checked_add(SCHEMED_HEADER_SIZE))
                .filter(|&end| end <= data.len())
                .ok_or_else(|| invalid("dict branch: truncated raw groups".into()))?;
            let groups = data[SCHEMED_HEADER_SIZE..end]
                .chunks_exact(group_len)
                .map(|group| RawGroup {
                    hashed: group[0] & RAW_GROUP_HASHED != 0,
                    prefix: group[1..].to_vec(),
                })
                .collect();
            (
                KeyScheme::PrefixHash { prefix_len, cap },
                RawGroups::from_sorted(groups)?,
                end,
            )
        } else {
            return Err(invalid("dict branch: invalid magic".into()));
        };
        let leaf_count = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
        let data_section_start = offset_table_start + leaf_count * 4;

        if data.len() < data_section_start {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "dict branch: truncated offset table",
            ));
        }

        let mut leaves = Vec::with_capacity(leaf_count);
        for i in 0..leaf_count {
            let table_pos = offset_table_start + i * 4;
            let relative =
                u32::from_le_bytes(data[table_pos..table_pos + 4].try_into().unwrap()) as usize;
            let mut pos = data_section_start + relative;

            // first_key
            let fk_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let first_key = data[pos..pos + fk_len].to_vec();
            pos += fk_len;

            // last_key
            let lk_len = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap()) as usize;
            pos += 4;
            let last_key = data[pos..pos + lk_len].to_vec();
            pos += lk_len;

            // entry_count
            let entry_count = u32::from_le_bytes(data[pos..pos + 4].try_into().unwrap());
            pos += 4;

            // address
            let addr_len = u16::from_le_bytes(data[pos..pos + 2].try_into().unwrap()) as usize;
            pos += 2;
            let address = String::from_utf8(data[pos..pos + addr_len].to_vec())
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

            leaves.push(BranchLeafEntry {
                first_key,
                last_key,
                entry_count,
                address,
            });
        }

        Ok(Self {
            leaves,
            key_scheme,
            raw_groups,
            layer_starts: Vec::new(),
        })
    }

    /// Each layer's place in `leaves`, the oldest first; none in an empty tree.
    pub fn layers(&self) -> impl DoubleEndedIterator<Item = std::ops::Range<usize>> + '_ {
        let count = if self.leaves.is_empty() {
            0
        } else {
            self.layer_starts.len() + 1
        };
        (0..count).map(|i| {
            let start = if i == 0 { 0 } else { self.layer_starts[i - 1] };
            let end = self.layer_starts.get(i).copied();
            start..end.unwrap_or(self.leaves.len())
        })
    }

    /// The tree's last key.
    pub fn last_key(&self) -> Option<&[u8]> {
        self.layers()
            .map(|layer| self.leaves[layer.end - 1].last_key.as_slice())
            .max()
    }

    /// How this tree keys values.
    pub fn keys(&self) -> KeyRules<'_> {
        KeyRules {
            scheme: self.key_scheme,
            raw: &self.raw_groups,
        }
    }

    /// The leaves that may hold keys in `[start, end)`; `end: None` runs
    /// past the last key. In key order within each layer.
    pub fn leaves_overlapping<'a>(
        &'a self,
        start: &'a [u8],
        end: Option<&'a [u8]>,
    ) -> impl Iterator<Item = usize> + 'a {
        self.layers().flat_map(move |layer| {
            let (from, leaves) = (layer.start, &self.leaves[layer]);
            let lo = leaves.partition_point(|leaf| leaf.last_key.as_slice() < start);
            let hi = match end {
                Some(end) => leaves.partition_point(|leaf| leaf.first_key.as_slice() < end),
                None => leaves.len(),
            };
            from + lo..from + hi.max(lo)
        })
    }

    /// The leaf of each layer whose key range contains `target_key`, the
    /// oldest layer's first. The key is in one of them at most.
    pub fn find_leaves<'a>(&'a self, target_key: &'a [u8]) -> impl Iterator<Item = usize> + 'a {
        self.layers()
            .filter_map(move |layer| self.find_leaf_in(layer, target_key))
    }

    /// The leaf of `layer` whose key range contains `target_key`, by binary
    /// search on `first_key`.
    pub fn find_leaf_in(&self, layer: std::ops::Range<usize>, target_key: &[u8]) -> Option<usize> {
        // The last leaf whose first_key <= target_key.
        let from = layer.start;
        let idx = self.leaves[layer]
            .partition_point(|leaf| leaf.first_key.as_slice() <= target_key)
            .checked_sub(1)?
            + from;
        (target_key <= self.leaves[idx].last_key.as_slice()).then_some(idx)
    }

    /// Total entry count across all leaves.
    pub fn total_entries(&self) -> u64 {
        self.leaves.iter().map(|l| l.entry_count as u64).sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn id_to_branch_key(id: u64) -> Vec<u8> {
        id.to_be_bytes().to_vec()
    }

    fn make_branch() -> DictBranch {
        DictBranch {
            leaves: vec![
                BranchLeafEntry {
                    first_key: id_to_branch_key(0),
                    last_key: id_to_branch_key(99),
                    entry_count: 100,
                    address: "cas://leaf_0".into(),
                },
                BranchLeafEntry {
                    first_key: id_to_branch_key(100),
                    last_key: id_to_branch_key(199),
                    entry_count: 100,
                    address: "cas://leaf_1".into(),
                },
                BranchLeafEntry {
                    first_key: id_to_branch_key(200),
                    last_key: id_to_branch_key(299),
                    entry_count: 100,
                    address: "cas://leaf_2".into(),
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn test_round_trip() {
        let branch = make_branch();
        let blob = branch.encode();
        let decoded = DictBranch::decode(&blob).unwrap();

        assert_eq!(decoded.leaves.len(), 3);
        assert_eq!(decoded.leaves[0].entry_count, 100);
        assert_eq!(decoded.leaves[0].address, "cas://leaf_0");
        assert_eq!(decoded.leaves[2].address, "cas://leaf_2");
    }

    /// A raw tree's branch is the `DTB1` it always was; a hashed tree's
    /// is `DTB2` and carries its scheme and raw groups back. Unknown schemes
    /// are refused.
    #[test]
    fn a_branch_records_its_key_scheme() {
        let raw = make_branch();
        let raw_blob = raw.encode();
        assert_eq!(raw_blob[..4], BRANCH_MAGIC);
        assert_eq!(
            DictBranch::decode(&raw_blob).unwrap().key_scheme,
            KeyScheme::Raw
        );

        let scheme = KeyScheme::PrefixHash {
            prefix_len: 4,
            cap: 300,
        };
        let mut raw_groups = RawGroups::default();
        raw_groups.insert(b"zzzz", false);
        raw_groups.insert(b"abcd", true);
        let hashed = DictBranch {
            key_scheme: scheme,
            raw_groups: raw_groups.clone(),
            ..make_branch()
        };
        let blob = hashed.encode();
        assert_eq!(blob[..4], SCHEMED_BRANCH_MAGIC);
        assert_eq!(blob.len(), raw_blob.len() + 8 + 2 * 5);
        let decoded = DictBranch::decode(&blob).unwrap();
        assert_eq!(decoded.key_scheme, scheme);
        assert_eq!(decoded.raw_groups, raw_groups);
        assert_eq!(decoded.leaves.len(), 3);
        assert_eq!(decoded.leaves[2].address, "cas://leaf_2");
        assert_eq!(decoded.find_leaves(&id_to_branch_key(150)).next(), Some(1));

        for scheme_byte in [0, 1, 9] {
            let mut other = blob.clone();
            other[8] = scheme_byte;
            assert!(DictBranch::decode(&other).is_err(), "{scheme_byte}");
        }
        let mut unsorted = blob.clone();
        unsorted[17..21].copy_from_slice(b"zzzz");
        assert!(DictBranch::decode(&unsorted).is_err());
        assert!(DictBranch::decode(&blob[..20]).is_err());
    }

    #[test]
    fn leaves_overlapping_a_range() {
        let branch = make_branch();
        let key = id_to_branch_key;
        assert!(branch.leaves_overlapping(&key(50), Some(&key(60))).eq(0..1));
        assert!(branch
            .leaves_overlapping(&key(50), Some(&key(150)))
            .eq(0..2));
        assert!(branch
            .leaves_overlapping(&key(99), Some(&key(100)))
            .eq(0..1));
        assert!(branch.leaves_overlapping(&key(150), None).eq(1..3));
        assert!(branch.leaves_overlapping(&key(300), None).eq(3..3));
    }

    /// A key is looked for in every layer, and a branch of one layer is
    /// written as it was before there were any.
    #[test]
    fn a_branch_keeps_its_layers() {
        let one = make_branch();
        let mut two = make_branch();
        two.leaves.push(BranchLeafEntry {
            first_key: id_to_branch_key(150),
            last_key: id_to_branch_key(400),
            entry_count: 2,
            address: "cas://leaf_3".into(),
        });
        two.layer_starts = vec![3];
        let blob = two.encode();
        assert_eq!(blob[..4], LAYERED_BRANCH_MAGIC);
        assert!(is_branch(&blob) && is_branch(&one.encode()) && !is_branch(b"DTB"));
        assert_eq!(one.encode()[..4], BRANCH_MAGIC);
        let two = DictBranch::decode(&blob).unwrap();
        let key = id_to_branch_key;
        assert!(two.layers().eq([0..3, 3..4]));
        assert!(two.find_leaves(&key(180)).eq([1, 3]));
        assert!(two.find_leaves(&key(300)).eq([3]));
        assert!(two.find_leaves(&key(20)).eq([0]));
        assert!(two.leaves_overlapping(&key(190), None).eq([1, 2, 3]));
        assert_eq!(two.last_key(), Some(key(400).as_slice()));
        assert_eq!(two.total_entries(), 302);
        for start in [0u32, 4] {
            let mut other = blob.clone();
            other[8..12].copy_from_slice(&start.to_le_bytes());
            assert!(DictBranch::decode(&other).is_err(), "{start}");
        }
        assert!(DictBranch::decode(&blob[..10]).is_err());
    }

    #[test]
    fn test_find_leaf_variable_keys() {
        let branch = DictBranch {
            leaves: vec![
                BranchLeafEntry {
                    first_key: b"aaa".to_vec(),
                    last_key: b"azz".to_vec(),
                    entry_count: 50,
                    address: "cas://a_leaf".into(),
                },
                BranchLeafEntry {
                    first_key: b"baa".to_vec(),
                    last_key: b"bzz".to_vec(),
                    entry_count: 50,
                    address: "cas://b_leaf".into(),
                },
            ],
            ..Default::default()
        };

        assert_eq!(branch.find_leaves(b"abc").next(), Some(0));
        assert_eq!(branch.find_leaves(b"bcd").next(), Some(1));
        assert_eq!(branch.find_leaves(b"zzz").next(), None);
    }

    #[test]
    fn test_empty_branch() {
        let branch = DictBranch::default();
        let blob = branch.encode();
        let decoded = DictBranch::decode(&blob).unwrap();
        assert_eq!(decoded.leaves.len(), 0);
        assert_eq!(decoded.find_leaves(b"anything").next(), None);
    }

    #[test]
    fn test_total_entries() {
        let branch = make_branch();
        assert_eq!(branch.total_entries(), 300);
    }
}
