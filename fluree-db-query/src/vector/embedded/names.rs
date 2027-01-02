//! What an index's documents are called, by their places in it.

use std::hash::BuildHasher;
use std::sync::Arc;

use hashbrown::{DefaultHashBuilder, HashTable};

/// Each document's ledger and IRI, and the place of each: held once, where the
/// vectors themselves are out of memory's way.
#[derive(Default)]
pub(super) struct Names {
    /// The ledgers they are of: one, most often.
    ledgers: Vec<Arc<str>>,
    /// Each one's ledger, of those, and its IRI.
    of: Vec<(u32, Box<str>)>,
    /// Their places, each found by its name.
    places: HashTable<u32>,
    hasher: DefaultHashBuilder,
}

impl Names {
    pub(super) fn len(&self) -> usize {
        self.of.len()
    }

    /// The document at `place`.
    pub(super) fn at(&self, place: usize) -> (&str, &str) {
        let (ledger, iri) = &self.of[place];
        (&self.ledgers[*ledger as usize], iri)
    }

    /// Where `document` is.
    pub(super) fn place(&self, document: (&str, &str)) -> Option<usize> {
        let found = self.places.find(self.hasher.hash_one(document), |place| {
            self.at(*place as usize) == document
        })?;
        Some(*found as usize)
    }

    /// Put `document`, which it has not, after the rest.
    pub(super) fn push(&mut self, document: (&str, &str)) {
        let (ledger, iri) = document;
        let held = self.ledgers.iter().position(|l| **l == *ledger);
        let ledger = held.unwrap_or_else(|| {
            self.ledgers.push(Arc::from(ledger));
            self.ledgers.len() - 1
        });
        let place = self.of.len() as u32;
        self.of.push((ledger as u32, iri.into()));
        let (of, ledgers, hasher) = (&self.of, &self.ledgers, &self.hasher);
        let hash = |place: &u32| {
            let (ledger, iri) = &of[*place as usize];
            hasher.hash_one((&*ledgers[*ledger as usize], &**iri))
        };
        self.places.insert_unique(hash(&place), place, hash);
    }

    /// Forget the one at `place`: the last takes its place.
    pub(super) fn swap_remove(&mut self, place: usize) {
        let last = self.of.len() - 1;
        let hash = self.hasher.hash_one(self.at(place));
        if let Ok(found) = self.places.find_entry(hash, |p| *p as usize == place) {
            found.remove();
        }
        if place != last {
            let hash = self.hasher.hash_one(self.at(last));
            if let Some(moved) = self.places.find_mut(hash, |p| *p as usize == last) {
                *moved = place as u32;
            }
        }
        self.of.swap_remove(place);
    }

    /// The memory they take, about.
    pub(super) fn bytes(&self) -> usize {
        // An IRI, its length and where it is, and its place.
        self.len() * 110
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_is_found_where_it_is_as_others_go() {
        let mut names = Names::default();
        let iri = |i: usize| format!("urn:{i}");
        let ledger = |i: usize| {
            if i.is_multiple_of(7) {
                "b:main"
            } else {
                "a:main"
            }
        };
        let mut left: Vec<usize> = (0..2_000).collect();
        for i in &left {
            names.push((ledger(*i), &iri(*i)));
        }
        for i in (0..2_000).step_by(3).chain([1_999, 1, 1_998]) {
            if let Some(place) = names.place((ledger(i), &iri(i))) {
                names.swap_remove(place);
                left.swap_remove(place);
            }
        }
        assert_eq!(names.len(), left.len());
        for (place, i) in left.iter().enumerate() {
            assert_eq!(names.at(place), (ledger(*i), &*iri(*i)));
            assert_eq!(names.place((ledger(*i), &iri(*i))), Some(place));
        }
        assert_eq!(names.place(("a:main", "urn:0")), None);
        assert_eq!(names.place(("b:main", "urn:1")), None);
    }
}
