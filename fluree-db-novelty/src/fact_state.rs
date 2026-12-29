//! `NoveltyFactState` — the current-state fact index for the in-memory novelty
//! window.
//!
//! This is **not** database-wide uniqueness. It records, per graph, the *latest
//! known op for a fact identity within the current novelty window* — i.e. what
//! `Novelty::apply_commit` needs to apply RDF set semantics without scanning the
//! sorted index vectors (and, once novelty is segmented, without scanning every
//! segment). Persisted-index duplicates are still resolved later by the overlay
//! cursor / index merge, exactly as today.
//!
//! ## Why it exists
//!
//! Dedup previously bisected the per-graph SPOT vector (`fact_currently_-
//! asserted_in_graph`). Segmented novelty removes that single sorted vector, so
//! the dedup oracle is lifted into this structure behind a seam. It is backed by
//! a persistent map (`imbl::OrdMap`) so `clone` is O(1) structural sharing —
//! preserving the novelty clone win under concurrent readers.
//!
//! ## Complexity
//!
//! `clone` is O(1), but `is_asserted` / `record` are **O(log novelty_facts)**
//! (a balanced-tree probe). This is still far cheaper than the old
//! O(total-novelty) index re-merge it replaced, and the `log` factor is
//! dominated by the per-commit segment build.
//!
//! ## Identity & graph scoping
//!
//! The key is the 128-bit digest of `(s, p, o, dt, m)`, as [`Flake`]'s `Hash`
//! gives them: equal exactly where `Flake`'s `Eq`, and so `same_identity`, is,
//! across the forms one number takes too. The facts themselves are held by the
//! novelty segments; keeping each here again, in full, made this map the
//! largest thing a ledger being written held. The digest is seeded anew in
//! each process and never leaves it, so nobody can write two facts it
//! confuses, and among a billion the chance of one such pair is under 10⁻²⁰.
//! Graph is **not** part of the key — `Flake` equality ignores `g`, so state is
//! held in a separate map per `g_id`.

use fluree_db_core::same_t::supersedes;
use fluree_db_core::{Flake, GraphId};
use imbl::OrdMap;
use std::hash::{BuildHasher, Hash, RandomState};
use std::sync::LazyLock;
use xxhash_rust::xxh3::Xxh3;

/// Fact identity within one graph: the digest of `(s, p, o, dt, m)`.
type FactKey = u128;

#[cfg(test)]
pub(crate) fn fact_state_key(f: &Flake) -> FactKey {
    key_of(f)
}

fn key_of(f: &Flake) -> FactKey {
    static SEED: LazyLock<u64> = LazyLock::new(|| RandomState::new().hash_one(0u8));
    let mut digest = Xxh3::with_seed(*SEED);
    f.hash(&mut digest);
    digest.digest128()
}

/// Per-graph "latest known op for an identity, within the current novelty
/// window." The stored value is `(t, op)`: the resolved transaction time and
/// op (`true` = currently asserted, `false` = currently retracted tombstone).
/// Cheap to clone (persistent map).
///
/// Trimming the window ([`Self::trim_through`]) moves a cutoff instead of
/// rebuilding the maps: an entry at or below it names an op the index now
/// holds, so it reads as absent, which is what a rebuild from the surviving
/// flakes would make it. Any op recorded after the trim has a higher `t`, so
/// it supersedes a stale entry under the same rule. Stale entries are
/// removed a bounded number at a time by [`Self::sweep`].
#[derive(Clone, Default)]
pub(crate) struct NoveltyFactState {
    /// By graph; absent for graphs with no novelty yet.
    pub(crate) graphs: OrdMap<GraphId, OrdMap<FactKey, (i64, bool)>>,
    /// Entries at or below this `t` are stale.
    cutoff: i64,
    /// By graph, where the sweep of stale entries resumes: absent when there
    /// is nothing left to sweep, `None` from the first key.
    sweep: OrdMap<GraphId, Option<FactKey>>,
}

impl NoveltyFactState {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    /// Is `flake`'s identity currently asserted in graph `g`'s novelty window?
    /// Absent identity → `false`.
    pub(crate) fn is_asserted(&self, g: GraphId, flake: &Flake) -> bool {
        self.graphs
            .get(&g)
            .and_then(|m| m.get(&key_of(flake)))
            .is_some_and(|&(t, op)| op && t > self.cutoff)
    }

    /// Forget graph `g`'s window entirely, as dropping the graph does.
    pub(crate) fn forget_graph(&mut self, g: GraphId) {
        self.graphs.remove(&g);
        self.sweep.remove(&g);
    }

    /// Drop the ops at or below `cutoff_t` from the window, as trimming
    /// novelty through it does. A graph whose remaining flakes `survivors`
    /// hands over is rebuilt from them now, so a trim that leaves few, or none,
    /// keeps none of the trimmed window resident on a ledger that goes idle;
    /// the rest move the cutoff and are swept by later commits (see
    /// [`NoveltyFactState`]).
    pub(crate) fn trim_through<'a, I>(
        &mut self,
        cutoff_t: i64,
        mut survivors: impl FnMut(GraphId) -> Option<I>,
    ) where
        I: Iterator<Item = &'a Flake>,
    {
        self.cutoff = self.cutoff.max(cutoff_t);
        let mut sweep = OrdMap::new();
        let graphs: Vec<GraphId> = self.graphs.keys().copied().collect();
        for g in graphs {
            let Some(flakes) = survivors(g) else {
                sweep.insert(g, None);
                continue;
            };
            self.graphs.remove(&g);
            for flake in flakes {
                self.record(g, flake);
            }
        }
        self.sweep = sweep;
    }

    /// Remove up to `budget` stale entries' worth of the maps, examining at
    /// most `budget` entries, so the cost of trimming spreads over the
    /// commits that follow it.
    pub(crate) fn sweep(&mut self, budget: usize) {
        let mut left = budget;
        while left > 0 {
            let Some((g, start)) = self.sweep.iter().next().map(|(g, k)| (*g, *k)) else {
                return;
            };
            let Some(m) = self.graphs.get_mut(&g) else {
                self.sweep.remove(&g);
                continue;
            };
            let lower = match start {
                Some(key) => std::ops::Bound::Excluded(key),
                None => std::ops::Bound::Unbounded,
            };
            let mut stale: Vec<FactKey> = Vec::new();
            let mut last: Option<FactKey> = None;
            let mut examined = 0usize;
            for (key, &(t, _)) in m.range((lower, std::ops::Bound::Unbounded)) {
                if examined == left {
                    break;
                }
                examined += 1;
                if t <= self.cutoff {
                    stale.push(*key);
                }
                last = Some(*key);
            }
            for key in &stale {
                m.remove(key);
            }
            if m.is_empty() {
                self.graphs.remove(&g);
            }
            left -= examined;
            if examined == 0 || left > 0 {
                // Reached the end of this graph's map.
                self.sweep.remove(&g);
            } else {
                self.sweep.insert(g, last);
            }
        }
    }

    /// Record `flake` as an op for its identity in graph `g`. Lifecycle
    /// resolution is **order-independent**: the highest-`t` op wins, and on a
    /// same-`t` tie the assert ([`fluree_db_core::same_t`]). That is the rule
    /// the query overlay (`resolve_overlay_ops`) and every index build apply,
    /// so `fact_state` cannot disagree with what a read would see no matter
    /// what order records arrive in (commit/batch order, the sorted bulk walk,
    /// or the `clear_up_to` rebuild).
    pub(crate) fn record(&mut self, g: GraphId, flake: &Flake) {
        let m = self.graphs.entry(g).or_default();
        let key = key_of(flake);
        let wins = match m.get(&key) {
            Some(&cur) => supersedes((flake.t, flake.op), cur),
            None => true,
        };
        if wins {
            m.insert(key, (flake.t, flake.op));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluree_db_core::{FlakeMeta, FlakeValue, Sid};

    fn mk(s: u16, t: i64, op: bool, lang: Option<&str>) -> Flake {
        Flake::new(
            Sid::new(1, format!("s{s}")),
            Sid::new(1, "p"),
            FlakeValue::Long(7),
            Sid::new(2, "long"),
            t,
            op,
            lang.map(FlakeMeta::with_lang),
        )
    }

    /// A bounded sweep removes stale entries only, across calls, and none
    /// of it changes an answer.
    #[test]
    fn sweep_removes_only_stale_entries_in_bounded_steps() {
        let mut fs = NoveltyFactState::new();
        for s in 0..100u16 {
            fs.record(0, &mk(s, i64::from(s % 10) + 1, true, None));
        }
        fs.trim_through(5, |_| None::<std::iter::Empty<&Flake>>);
        let live = |fs: &NoveltyFactState| {
            (0..100u16)
                .filter(|&s| fs.is_asserted(0, &mk(s, 0, true, None)))
                .count()
        };
        assert_eq!(live(&fs), 50);
        let mut steps = 0;
        while !fs.sweep.is_empty() {
            fs.sweep(7);
            assert_eq!(live(&fs), 50);
            steps += 1;
        }
        assert!(steps > 10, "the sweep took bounded steps ({steps})");
        assert_eq!(
            fs.graphs.get(&0).unwrap().len(),
            50,
            "only stale entries removed"
        );
    }

    /// One fact is one key, whichever form its number takes, and any part of
    /// its identity that differs is another.
    #[test]
    fn a_key_is_a_facts_identity() {
        let of = |o: FlakeValue, dt: &str, m: Option<FlakeMeta>| {
            Flake::new(
                Sid::new(1, "s"),
                Sid::new(1, "p"),
                o,
                Sid::new(2, dt),
                1,
                true,
                m,
            )
        };
        let text = |t: &str| FlakeValue::String(t.into());
        let same = [
            of(FlakeValue::Long(3), "integer", None),
            of(FlakeValue::Double(3.0), "integer", None),
            of(FlakeValue::BigInt(Box::new(3.into())), "integer", None),
        ];
        let distinct = [
            same[0].clone(),
            of(FlakeValue::Long(3), "long", None),
            of(FlakeValue::Double(3.5), "integer", None),
            of(text("3"), "string", None),
            of(FlakeValue::Json("3".into()), "string", None),
            of(text("3"), "langString", Some(FlakeMeta::with_lang("en"))),
            of(text("3"), "langString", Some(FlakeMeta::with_lang("de"))),
        ];
        for (i, a) in same.iter().chain(&distinct).enumerate() {
            for (j, b) in same.iter().chain(&distinct).enumerate() {
                assert_eq!(key_of(a) == key_of(b), a == b, "{i} {j}");
                assert_eq!(a == b, a.o.cmp(&b.o).is_eq() && a.dt == b.dt && a.m == b.m);
            }
        }
    }

    #[test]
    fn assert_then_retract_then_reassert() {
        // A real lifecycle is a sequence of distinct-`t` commits.
        let mut fs = NoveltyFactState::new();
        let f = mk(1, 0, true, None); // `t` irrelevant to identity lookup
        assert!(!fs.is_asserted(0, &f), "absent => not asserted");
        fs.record(0, &mk(1, 1, true, None));
        assert!(fs.is_asserted(0, &f));
        fs.record(0, &mk(1, 2, false, None)); // retract @ later t
        assert!(!fs.is_asserted(0, &f), "retract tombstones");
        fs.record(0, &mk(1, 3, true, None)); // reassert @ later t
        assert!(fs.is_asserted(0, &f), "later reassert wins");
    }

    #[test]
    fn same_t_assert_holds_order_independent() {
        // A same-`t` assert+retract of one identity resolves to PRESENT (the
        // assert holds), matching overlay lifecycle resolution and every index
        // build — regardless of the order the two ops are recorded.
        let mut fs = NoveltyFactState::new();
        fs.record(0, &mk(1, 5, true, None));
        fs.record(0, &mk(1, 5, false, None));
        assert!(
            fs.is_asserted(0, &mk(1, 5, true, None)),
            "assert then retract"
        );

        let mut fs2 = NoveltyFactState::new();
        fs2.record(0, &mk(2, 5, false, None));
        fs2.record(0, &mk(2, 5, true, None));
        assert!(
            fs2.is_asserted(0, &mk(2, 5, true, None)),
            "retract then assert"
        );
    }

    #[test]
    fn highest_t_wins_regardless_of_record_order() {
        // An older op recorded after a newer one must not clobber it.
        let mut fs = NoveltyFactState::new();
        fs.record(0, &mk(1, 9, true, None)); // newer assert recorded first
        fs.record(0, &mk(1, 2, false, None)); // older retract recorded after
        assert!(
            fs.is_asserted(0, &mk(1, 9, true, None)),
            "stale lower-t op cannot override the resolved latest op"
        );
    }

    #[test]
    fn graphs_are_independent() {
        let mut fs = NoveltyFactState::new();
        let f = mk(1, 1, true, None);
        fs.record(1, &f);
        assert!(fs.is_asserted(1, &f));
        assert!(!fs.is_asserted(0, &f), "default graph unaffected");
        assert!(!fs.is_asserted(2, &f), "other graph unaffected");
    }

    #[test]
    fn meta_is_part_of_identity() {
        let mut fs = NoveltyFactState::new();
        fs.record(0, &mk(1, 1, true, Some("en")));
        assert!(fs.is_asserted(0, &mk(1, 1, true, Some("en"))));
        assert!(
            !fs.is_asserted(0, &mk(1, 1, true, Some("fr"))),
            "different lang = different identity"
        );
        assert!(
            !fs.is_asserted(0, &mk(1, 1, true, None)),
            "no-meta = different identity"
        );
    }

    /// Two language tags at the SAME list position are two identities.
    ///
    /// [`meta_is_part_of_identity`] above reads as if it covers this, and does
    /// not: every meta it builds has `i: None`, and `FlakeMeta`'s ordering only
    /// used to consult `lang` when neither side carried a list index. So
    /// `{en, i: 0}` and `{fr, i: 0}` were one `FactKey` slot, `is_asserted`
    /// answered `true` for a fact this map had never seen, and the per-commit
    /// dedup dropped it (#1711). The key carries no `t`, so it bit across any
    /// two commits, not only same-`t` ones.
    #[test]
    fn one_list_position_under_two_language_tags_is_two_identities() {
        fn at(lang: &str, i: i32, t: i64, op: bool) -> Flake {
            Flake::new(
                Sid::new(1, "s1"),
                Sid::new(1, "p"),
                FlakeValue::Long(7),
                Sid::new(2, "long"),
                t,
                op,
                Some(FlakeMeta {
                    lang: Some(lang.to_string()),
                    i: Some(i),
                    list: 0,
                }),
            )
        }

        let mut fs = NoveltyFactState::new();
        fs.record(0, &at("en", 0, 1, true));
        assert!(fs.is_asserted(0, &at("en", 0, 1, true)));
        assert!(
            !fs.is_asserted(0, &at("fr", 0, 1, true)),
            "a second tag at the same list position is a distinct fact, \
             not one already asserted"
        );

        // Both recorded: retracting one must not tombstone the other.
        fs.record(0, &at("fr", 0, 2, true));
        fs.record(0, &at("en", 0, 3, false));
        assert!(!fs.is_asserted(0, &at("en", 0, 3, false)), "@en retracted");
        assert!(
            fs.is_asserted(0, &at("fr", 0, 2, true)),
            "@fr must survive its twin's retraction"
        );
    }
}
