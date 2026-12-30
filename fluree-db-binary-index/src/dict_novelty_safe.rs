//! Unified, "safe" DictNovelty population helpers.
//!
//! Goal: ensure we **never** allocate a novelty ID for an entry that already exists in the
//! persisted dictionaries (`BinaryIndexStore`). This prevents multiple internal IDs from
//! decoding to the same logical IRI / string.

use crate::BinaryIndexStore;
use fluree_db_core::{DictNovelty, Flake, FlakeValue, Sid, TripleTermValue};
use indexmap::map::Entry;
use indexmap::IndexMap;
use rustc_hash::FxBuildHasher;
use std::hash::Hash;
use std::io;
use std::sync::Arc;

/// Entries some flakes name, in the order they first do, and the earliest
/// commit that names each.
type Named<K> = IndexMap<K, i64, FxBuildHasher>;

fn name<K: Hash + Eq>(named: &mut Named<K>, key: K, t: i64) {
    match named.entry(key) {
        Entry::Occupied(mut seen) => *seen.get_mut() = t.min(*seen.get()),
        Entry::Vacant(new) => {
            new.insert(t);
        }
    }
}

/// What some flakes name that a dictionary gives an id.
#[derive(Default)]
struct Names<'a> {
    subjects: Named<(u16, &'a str)>,
    strings: Named<&'a str>,
    /// A nested term before the one that names it: the outer term's key
    /// names its handle.
    terms: Vec<(&'a Arc<TripleTermValue>, i64)>,
}

impl<'a> Names<'a> {
    fn subject(&mut self, sid: &'a Sid, t: i64) {
        name(&mut self.subjects, (sid.namespace_code, &*sid.name), t);
    }

    fn object(&mut self, value: &'a FlakeValue, t: i64) {
        match value {
            FlakeValue::Ref(sid) => self.subject(sid, t),
            FlakeValue::String(s) | FlakeValue::Json(s) => name(&mut self.strings, s, t),
            FlakeValue::TripleTerm(term) => {
                self.subject(&term.s, t);
                self.object(&term.o, t);
                self.terms.push((term, t));
            }
            _ => {}
        }
    }
}

/// Populate `DictNovelty` from a flake iterator, without shadowing persisted entries.
///
/// Contract:
/// - persisted dict wins (no novelty allocation)
/// - then novelty dict wins (no duplicate novelty allocation)
/// - then allocate
///
/// The persisted dictionary is asked for all of them at once: each of its
/// leaves is read once, and those not on this machine side by side.
pub fn populate_dict_novelty_safe<'a>(
    dict_novelty: &mut DictNovelty,
    store: Option<&BinaryIndexStore>,
    flakes: impl IntoIterator<Item = &'a Flake>,
) -> io::Result<()> {
    dict_novelty.ensure_initialized();

    let mut names = Names::default();
    for flake in flakes {
        names.subject(&flake.s, flake.t);
        names.object(&flake.o, flake.t);
    }
    let Names {
        mut subjects,
        mut strings,
        terms,
    } = names;
    // What the novelty layer knows was settled when it was named before.
    subjects.retain(|(ns, name), _| dict_novelty.subjects.find_subject(*ns, name).is_none());
    strings.retain(|value, _| dict_novelty.strings.find_string(value).is_none());

    if let Some(store) = store {
        let asked: Vec<(u16, &str)> = subjects.keys().copied().collect();
        let mut held = store.find_subject_ids_by_parts(&asked)?.into_iter();
        subjects.retain(|_, _| held.next().flatten().is_none());
        let asked: Vec<&str> = strings.keys().copied().collect();
        let mut held = store.find_string_ids(&asked)?.into_iter();
        strings.retain(|_, _| held.next().flatten().is_none());
    }

    for ((ns, name), t) in subjects {
        dict_novelty.subjects.assign_or_lookup_at(ns, name, t);
    }
    for (value, t) in strings {
        dict_novelty.strings.assign_or_lookup_at(value, t);
    }
    // A term is registered whether or not the index holds it: readers try
    // the persisted dictionary first.
    for (term, t) in terms {
        dict_novelty.terms.assign_or_lookup_at(term, t);
    }
    Ok(())
}
