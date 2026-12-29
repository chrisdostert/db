//! Query rewrite: a triple and the geometry filter over its object →
//! [`Pattern::MapSearch`], read from the map order of the index.
//!
//! These become one search, whichever side of the function the object is on:
//!
//! - `?s ex:at ?loc . BIND(geof:distance(?loc, P) AS ?d) FILTER(?d < 500)`
//! - `?s ex:at ?loc . FILTER(geof:distance(?loc, P) < 500)`
//! - `?s ex:boundary ?b . FILTER(geof:sfContains(?b, P))`, `geof:sfWithin` and
//!   `geof:sfIntersects` alike
//!
//! where `P` is a constant geometry or a variable another pattern binds. One
//! rewrite serves SPARQL and JSON-LD queries.

use crate::fast_path_outcome::{stamp_fast_path, FastPathFallback, FastPathOutcome};
use crate::filter::contains_exists;
use crate::ir::triple::{Ref, Term, TriplePattern};
use crate::ir::{Expression, FlakeValue, Function, GraphName, MapSearchPattern, MapTest, Pattern};
use crate::map_search::{estimated_rows, MapIndex};
use crate::var_registry::VarId;
use bigdecimal::ToPrimitive;
use fluree_db_core::Sid;

/// The rewrite in each scope with `indexes` to read, one per graph it can name,
/// at the scope's `t`. The patterns stay as written in any other. The `map_search` routing site is stamped either way when the query
/// has a shape to rewrite. `indexes` is asked for the query's own scope
/// (`None`) and for each `GRAPH` block, whose graph can be read at another `t`,
/// through an index of its own or none.
pub fn rewrite_map_patterns<F>(
    patterns: Vec<Pattern>,
    encode_iri: &F,
    indexes: &dyn Fn(Option<&GraphName>) -> Option<Vec<MapIndex>>,
) -> Vec<Pattern>
where
    F: Fn(&str) -> Option<Sid>,
{
    let mut found = Found::default();
    let patterns = rewrite_scope(patterns, encode_iri, indexes, None, &[], &mut found);
    if found.shape {
        let outcome = if found.rewritten {
            FastPathOutcome::Proceed
        } else {
            FastPathOutcome::Fallback(FastPathFallback::GateDeclined)
        };
        stamp_fast_path("map_search", outcome);
    }
    patterns
}

/// What a rewrite met: a shape it handles, and one it rewrote.
#[derive(Default)]
struct Found {
    shape: bool,
    rewritten: bool,
}

fn rewrite_scope<F>(
    patterns: Vec<Pattern>,
    encode_iri: &F,
    indexes: &dyn Fn(Option<&GraphName>) -> Option<Vec<MapIndex>>,
    scope: Option<&GraphName>,
    outer: &[VarId],
    found: &mut Found,
) -> Vec<Pattern>
where
    F: Fn(&str) -> Option<Sid>,
{
    // Nested scopes first. A Service block reads a remote endpoint, which has
    // no index here, and a Subquery is planned on its own. An OPTIONAL's own
    // filters read what the patterns before it bind (SPARQL 1.1 §18.2.2.6), so
    // its search can look around those.
    let mut before: Vec<VarId> = Vec::new();
    let mut patterns: Vec<Pattern> = patterns
        .into_iter()
        .map(|p| {
            let produced = p.produced_vars();
            let p = match p {
                Pattern::Service(_) | Pattern::Subquery(_) => p,
                Pattern::Graph { name, patterns } => {
                    let patterns =
                        rewrite_scope(patterns, encode_iri, indexes, Some(&name), &[], found);
                    Pattern::Graph { name, patterns }
                }
                Pattern::Optional(inner) => Pattern::Optional(rewrite_scope(
                    inner, encode_iri, indexes, scope, &before, found,
                )),
                other => other.map_subpatterns(&mut |xs| {
                    rewrite_scope(xs, encode_iri, indexes, scope, &[], found)
                }),
            };
            before.extend(produced);
            p
        })
        .collect();

    let mut read = None;
    while let Some(mut search) =
        (0..patterns.len()).find_map(|i| search_at(&patterns, i, outer, encode_iri))
    {
        found.shape = true;
        let Some(read) = read.get_or_insert_with(|| indexes(scope)) else {
            break;
        };
        search.pattern.rows = estimated_rows(&search.pattern, read);
        found.rewritten = true;
        search.apply(&mut patterns);
    }
    patterns
}

/// A search, and the patterns it takes the place of.
struct Search {
    pattern: MapSearchPattern,
    triple: usize,
    bind: Option<usize>,
    filter: usize,
    /// What the filter tests besides.
    rest: Vec<Expression>,
}

impl Search {
    fn apply(self, patterns: &mut Vec<Pattern>) {
        patterns[self.triple] = Pattern::MapSearch(self.pattern);
        let mut gone: Vec<usize> = self.bind.into_iter().collect();
        if self.rest.is_empty() {
            gone.push(self.filter);
        } else {
            patterns[self.filter] = Pattern::Filter(match <[_; 1]>::try_from(self.rest) {
                Ok([one]) => one,
                Err(several) => Expression::and(several),
            });
        }
        gone.sort_unstable();
        gone.into_iter().rev().for_each(|i| {
            patterns.remove(i);
        });
    }
}

/// The search one of the tests of the filter at `filter` makes, if any does.
fn search_at<F>(
    patterns: &[Pattern],
    filter: usize,
    outer: &[VarId],
    encode_iri: &F,
) -> Option<Search>
where
    F: Fn(&str) -> Option<Sid>,
{
    let Pattern::Filter(expr) = &patterns[filter] else {
        return None;
    };
    let tests = conjuncts(expr);
    tests.iter().enumerate().find_map(|(i, test)| {
        let (args, bind, test) = map_test(patterns, test)?;
        let (triple, pattern) = [(0, 1), (1, 0)]
            .into_iter()
            .filter_map(|(shape, place)| {
                let test = match &test {
                    MapTest::Relates { relation, .. } => MapTest::Relates {
                        relation: relation.clone(),
                        shape_first: shape == 0,
                    },
                    near => near.clone(),
                };
                let skip = [Some(filter), bind];
                search_of(
                    patterns,
                    &args[shape],
                    &args[place],
                    &test,
                    skip,
                    outer,
                    encode_iri,
                )
            })
            // Of two properties, the search reads the one whose subject the
            // rest of the query says less of. Of two said as much of, it reads
            // what does the containing: a place has fewer boundaries around it
            // than a boundary has places in it.
            .min_by_key(|(_, p)| (narrowed(patterns, p.subject_var), contained(&p.test)))?;
        let mut rest: Vec<Expression> = tests.iter().map(|&test| test.clone()).collect();
        rest.remove(i);
        Some(Search {
            pattern,
            triple,
            bind,
            filter,
            rest,
        })
    })
}

/// The tests a filter's top-level `&&`s join: a row passes when all hold.
fn conjuncts(expr: &Expression) -> Vec<&Expression> {
    match expr {
        Expression::Call {
            func: Function::And,
            args,
        } => args.iter().flat_map(conjuncts).collect(),
        one => vec![one],
    }
}

/// The two geometries `expr` tests, the BIND its distance is from, and the test.
fn map_test<'a>(
    patterns: &'a [Pattern],
    expr: &'a Expression,
) -> Option<(&'a [Expression], Option<usize>, MapTest)> {
    let Expression::Call { func, args } = expr else {
        return None;
    };
    let [a, b] = args.as_slice() else {
        return None;
    };
    let near = |distance, meters, closed| {
        let meters = number(meters).filter(|m| *m >= 0.0)?;
        let (args, bind, distance_var) = distance_of(patterns, distance)?;
        let test = MapTest::Near {
            meters,
            closed,
            distance_var,
        };
        Some((args, bind, test))
    };
    match func {
        Function::Lt => near(a, b, false),
        Function::Le => near(a, b, true),
        Function::Gt => near(b, a, false),
        Function::Ge => near(b, a, true),
        Function::GeofSfContains | Function::GeofSfWithin | Function::GeofSfIntersects => Some((
            args,
            None,
            MapTest::Relates {
                relation: func.clone(),
                shape_first: true,
            },
        )),
        _ => None,
    }
}

type Distance<'a> = (&'a [Expression], Option<usize>, Option<VarId>);

/// The points `expr` is the distance of, written out or by a BIND's variable.
fn distance_of<'a>(patterns: &'a [Pattern], expr: &'a Expression) -> Option<Distance<'a>> {
    match expr {
        Expression::Call {
            func: Function::GeofDistance,
            args,
        } if args.len() == 2 => Some((args, None, None)),
        Expression::Var(distance) => patterns.iter().enumerate().find_map(|(i, p)| match p {
            Pattern::Bind { var, expr } if var == distance => match expr {
                Expression::Call { .. } => {
                    distance_of(patterns, expr).map(|(args, ..)| (args, Some(i), Some(*distance)))
                }
                _ => None,
            },
            _ => None,
        }),
        _ => None,
    }
}

fn number(expr: &Expression) -> Option<f64> {
    match expr {
        Expression::Const(FlakeValue::Long(n)) => Some(*n as f64),
        Expression::Const(FlakeValue::Double(n)) => Some(*n),
        Expression::Const(FlakeValue::Decimal(n)) => n.to_f64(),
        _ => None,
    }
}

/// The search that finds `shape` by a triple of its own, given `place`, which
/// `outer` may bind. A shape it binds is joined with, not searched for.
fn search_of<F>(
    patterns: &[Pattern],
    shape: &Expression,
    place: &Expression,
    test: &MapTest,
    skip: [Option<usize>; 2],
    outer: &[VarId],
    encode_iri: &F,
) -> Option<(usize, MapSearchPattern)>
where
    F: Fn(&str) -> Option<Sid>,
{
    let Expression::Var(shape_var) = shape else {
        return None;
    };
    let others = |triple: usize| {
        patterns
            .iter()
            .enumerate()
            .filter(move |(i, _)| *i != triple && !skip.contains(&Some(*i)))
            .map(|(_, p)| p)
    };
    patterns.iter().enumerate().find_map(|(triple, p)| {
        let Pattern::Triple(TriplePattern {
            s: Ref::Var(subject_var),
            p: predicate,
            o: Term::Var(o),
            dtc: None,
        }) = p
        else {
            return None;
        };
        if o != shape_var || subject_var == shape_var {
            return None;
        }
        let predicate = match predicate {
            Ref::Sid(sid) => sid.clone(),
            Ref::Iri(iri) => encode_iri(iri)?,
            Ref::Var(_) => return None,
        };
        let place_bound = match place {
            Expression::Const(FlakeValue::String(_) | FlakeValue::GeoPoint(_)) => true,
            Expression::Call { .. } => {
                place.referenced_vars().is_empty() && !contains_exists(place)
            }
            Expression::Var(v) => {
                v != shape_var
                    && v != subject_var
                    && (outer.contains(v) || others(triple).any(|p| p.produced_vars().contains(v)))
            }
            _ => false,
        };
        // The search binds the geometry as a value, which another pattern would
        // join with one in the index's encoding. An expression reads either.
        let joined = others(triple).any(|p| match p {
            Pattern::Filter(expr) | Pattern::Bind { expr, .. } => {
                contains_exists(expr) && p.referenced_vars().contains(shape_var)
            }
            _ => p.referenced_vars().contains(shape_var),
        });
        (place_bound && !joined && !outer.contains(shape_var)).then(|| {
            (
                triple,
                MapSearchPattern {
                    predicate,
                    subject_var: *subject_var,
                    shape_var: *shape_var,
                    place: place.clone(),
                    test: test.clone(),
                    rows: 0.0,
                },
            )
        })
    })
}

/// How many patterns tie `subject` to something the query names.
fn narrowed(patterns: &[Pattern], subject: VarId) -> usize {
    patterns
        .iter()
        .filter(|p| match p {
            Pattern::Triple(tp) => {
                matches!(tp.s, Ref::Var(s) if s == subject)
                    && !matches!(tp.o, Term::Var(_))
                    && !tp.p.is_rdf_type()
            }
            Pattern::Values { vars, .. } => vars.contains(&subject),
            _ => false,
        })
        .count()
}

/// Whether the geometry searched for is the one that lies in the other.
fn contained(test: &MapTest) -> bool {
    matches!(
        test,
        MapTest::Relates {
            relation: Function::GeofSfWithin,
            shape_first: true
        } | MapTest::Relates {
            relation: Function::GeofSfContains,
            shape_first: false
        }
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::var_registry::VarRegistry;

    fn mock_encoder(iri: &str) -> Option<Sid> {
        match iri {
            "http://example.org/location" => Some(Sid::new(1, "location")),
            "http://example.org/name" => Some(Sid::new(2, "name")),
            _ => None,
        }
    }

    #[test]
    fn test_basic_rewrite() {
        let mut vars = VarRegistry::new();
        let place_var = vars.get_or_insert("?place");
        let loc_var = vars.get_or_insert("?loc");
        let dist_var = vars.get_or_insert("?dist");

        let pred_sid = Sid::new(1, "location");

        // Build: Triple(?place, location, ?loc), Bind(?dist = distance), Filter(?dist < 1000)
        let patterns = vec![
            Pattern::Triple(TriplePattern::new(
                Ref::Var(place_var),
                Ref::Sid(pred_sid.clone()),
                Term::Var(loc_var),
            )),
            Pattern::Bind {
                var: dist_var,
                expr: Expression::Call {
                    func: Function::GeofDistance,
                    args: vec![
                        Expression::Var(loc_var),
                        Expression::Const(FlakeValue::String("POINT(2.35 48.86)".to_string())),
                    ],
                },
            },
            Pattern::Filter(Expression::lt(
                Expression::Var(dist_var),
                Expression::Const(FlakeValue::Long(1000)),
            )),
        ];

        let result = rewrite_map_patterns(patterns, &mock_encoder, &|_| Some(Vec::new()));

        // Should have one map search pattern
        assert_eq!(result.len(), 1);
        match &result[0] {
            Pattern::MapSearch(gsp) => {
                assert_eq!(gsp.predicate, pred_sid);
                assert_eq!(gsp.subject_var, place_var);
                assert_eq!(gsp.shape_var, loc_var);
                assert!(matches!(
                    gsp.test,
                    MapTest::Near { meters: 1000.0, closed: false, distance_var: Some(d) } if d == dist_var
                ));
            }
            _ => panic!("Expected MapSearch pattern"),
        }
    }

    /// A filter over the geometry is evaluated on what the search binds; a
    /// pattern that joins on it keeps the triple.
    #[test]
    fn a_geometry_another_pattern_joins_on_keeps_its_triple() {
        let mut vars = VarRegistry::new();
        let [place, loc, dist, other] =
            ["?place", "?loc", "?dist", "?other"].map(|v| vars.get_or_insert(v));
        let at = |s| {
            Pattern::Triple(TriplePattern::new(
                Ref::Var(s),
                Ref::Sid(Sid::new(1, "location")),
                Term::Var(loc),
            ))
        };
        let near = [
            at(place),
            Pattern::Bind {
                var: dist,
                expr: distance(Expression::Var(loc), text("POINT(2.35 48.86)")),
            },
            Pattern::Filter(Expression::lt(Expression::Var(dist), number_of(1000))),
        ];
        let rewritten = |extra: Pattern| {
            let mut patterns = near.to_vec();
            patterns.push(extra);
            rewrite_map_patterns(patterns, &mock_encoder, &|_| Some(Vec::new()))
        };
        assert_eq!(rewritten(at(other)).len(), 4);
        let filter = Pattern::Filter(Expression::eq(Expression::Var(loc), text("test")));
        assert!(matches!(
            rewritten(filter).as_slice(),
            [Pattern::MapSearch(_), Pattern::Filter(_)]
        ));
    }

    fn text(wkt: &str) -> Expression {
        Expression::Const(FlakeValue::String(wkt.to_string()))
    }

    fn number_of(n: i64) -> Expression {
        Expression::Const(FlakeValue::Long(n))
    }

    fn distance(a: Expression, b: Expression) -> Expression {
        Expression::call(Function::GeofDistance, vec![a, b])
    }

    /// The searches a filter over `?a ex:location ?x . ?b ex:name ?y` makes,
    /// each as (its geometry, its place, its test), and the patterns left.
    fn searches(filter: Expression, more: Vec<Pattern>) -> (Vec<MapSearchPattern>, usize) {
        let triple = |s, p, o| {
            Pattern::Triple(TriplePattern::new(
                Ref::Var(VarId(s)),
                Ref::Sid(Sid::new(1, p)),
                Term::Var(VarId(o)),
            ))
        };
        let mut patterns = vec![triple(0, "location", 1), triple(2, "name", 3)];
        patterns.extend(more);
        patterns.push(Pattern::Filter(filter));
        let left = rewrite_map_patterns(patterns, &mock_encoder, &|_| Some(Vec::new()));
        let count = left.len();
        let searches = left.into_iter().filter_map(|p| match p {
            Pattern::MapSearch(search) => Some(search),
            _ => None,
        });
        (searches.collect(), count)
    }

    #[test]
    fn every_way_to_write_a_test_makes_the_same_search() {
        use Function::{GeofSfContains, GeofSfIntersects, GeofSfWithin};
        let (x, y) = (Expression::Var(VarId(1)), Expression::Var(VarId(3)));
        let area = text("POLYGON((0 0, 1 0, 1 1, 0 0))");
        for relation in [GeofSfContains, GeofSfIntersects, GeofSfWithin] {
            for first in [true, false] {
                let args = match first {
                    true => vec![x.clone(), area.clone()],
                    false => vec![area.clone(), x.clone()],
                };
                let (found, left) = searches(Expression::call(relation.clone(), args), vec![]);
                assert_eq!((found.len(), left), (1, 2));
                assert_eq!(
                    (found[0].subject_var, found[0].shape_var),
                    (VarId(0), VarId(1))
                );
                assert!(matches!(&found[0].test,
                    MapTest::Relates { relation: r, shape_first } if *r == relation && *shape_first == first));
            }
        }
        let at = text("POINT(1 1)");
        for (filter, is_closed) in [
            (
                Expression::lt(distance(x.clone(), at.clone()), number_of(5)),
                false,
            ),
            (
                Expression::le(distance(at.clone(), x.clone()), number_of(5)),
                true,
            ),
            (
                Expression::gt(number_of(5), distance(x.clone(), at.clone())),
                false,
            ),
        ] {
            let (found, left) = searches(filter, vec![]);
            assert_eq!((found.len(), left), (1, 2));
            assert!(matches!(found[0].test,
                MapTest::Near { meters: 5.0, closed, distance_var: None } if closed == is_closed));
        }
        // Farther than, and no distance at all.
        for filter in [
            Expression::gt(distance(x.clone(), at.clone()), number_of(5)),
            Expression::lt(distance(x.clone(), at), number_of(-5)),
            Expression::lt(x.clone(), y.clone()),
        ] {
            assert_eq!(searches(filter, vec![]).0.len(), 0);
        }
    }

    #[test]
    fn a_test_between_two_properties_searches_the_open_one() {
        let (x, y) = (Expression::Var(VarId(1)), Expression::Var(VarId(3)));
        let contains = Expression::call(Function::GeofSfContains, vec![x, y]);
        let searched = |more| {
            let (found, _) = searches(contains.clone(), more);
            assert_eq!(found.len(), 1);
            (found[0].shape_var, found[0].place.referenced_vars())
        };
        let named = |s| {
            Pattern::Triple(TriplePattern::new(
                Ref::Var(VarId(s)),
                Ref::Sid(Sid::new(1, "name")),
                Term::Value(FlakeValue::String("x".into())),
            ))
        };
        // Nothing said of either: the one that contains.
        assert_eq!(searched(vec![]), (VarId(1), vec![VarId(3)]));
        assert_eq!(searched(vec![named(2)]), (VarId(1), vec![VarId(3)]));
        assert_eq!(searched(vec![named(0)]), (VarId(3), vec![VarId(1)]));
    }

    #[test]
    fn what_a_filter_tests_besides_stays_a_filter() {
        let x = Expression::Var(VarId(1));
        let near = Expression::lt(distance(x, text("POINT(1 1)")), number_of(5));
        let other = |n| Expression::eq(Expression::Var(VarId(3)), number_of(n));
        let filter = Expression::and(vec![
            other(1),
            Expression::and(vec![near.clone(), other(2)]),
        ]);
        let (found, left) = searches(filter, vec![]);
        assert_eq!((found.len(), left), (1, 3));
        // An `||` is no conjunction.
        let either = Expression::or(vec![near, other(1)]);
        assert_eq!(searches(either, vec![]).0.len(), 0);
    }

    #[test]
    fn test_no_filter_no_rewrite() {
        let mut vars = VarRegistry::new();
        let place_var = vars.get_or_insert("?place");
        let loc_var = vars.get_or_insert("?loc");
        let dist_var = vars.get_or_insert("?dist");

        let pred_sid = Sid::new(1, "location");

        // Build: Triple + Bind without Filter
        let patterns = vec![
            Pattern::Triple(TriplePattern::new(
                Ref::Var(place_var),
                Ref::Sid(pred_sid.clone()),
                Term::Var(loc_var),
            )),
            Pattern::Bind {
                var: dist_var,
                expr: Expression::Call {
                    func: Function::GeofDistance,
                    args: vec![
                        Expression::Var(loc_var),
                        Expression::Const(FlakeValue::String("POINT(2.35 48.86)".to_string())),
                    ],
                },
            },
        ];

        let result = rewrite_map_patterns(patterns.clone(), &mock_encoder, &|_| Some(Vec::new()));

        // Should be unchanged - no Filter means no rewrite
        assert_eq!(result.len(), 2);
        assert!(matches!(&result[0], Pattern::Triple(_)));
        assert!(matches!(&result[1], Pattern::Bind { .. }));
    }

    #[test]
    fn test_variable_predicate_skipped() {
        let mut vars = VarRegistry::new();
        let place_var = vars.get_or_insert("?place");
        let pred_var = vars.get_or_insert("?pred");
        let loc_var = vars.get_or_insert("?loc");
        let dist_var = vars.get_or_insert("?dist");

        // Build with variable predicate
        let patterns = vec![
            Pattern::Triple(TriplePattern::new(
                Ref::Var(place_var),
                Ref::Var(pred_var), // Variable predicate!
                Term::Var(loc_var),
            )),
            Pattern::Bind {
                var: dist_var,
                expr: Expression::Call {
                    func: Function::GeofDistance,
                    args: vec![
                        Expression::Var(loc_var),
                        Expression::Const(FlakeValue::String("POINT(2.35 48.86)".to_string())),
                    ],
                },
            },
            Pattern::Filter(Expression::lt(
                Expression::Var(dist_var),
                Expression::Const(FlakeValue::Long(1000)),
            )),
        ];

        let result = rewrite_map_patterns(patterns.clone(), &mock_encoder, &|_| Some(Vec::new()));

        // Should be unchanged - variable predicate can't be rewritten
        assert_eq!(result.len(), 3);
        assert!(matches!(&result[0], Pattern::Triple(_)));
    }

    #[test]
    fn test_iri_predicate_encoded() {
        let mut vars = VarRegistry::new();
        let place_var = vars.get_or_insert("?place");
        let loc_var = vars.get_or_insert("?loc");
        let dist_var = vars.get_or_insert("?dist");

        // Build with IRI predicate
        let patterns = vec![
            Pattern::Triple(TriplePattern::new(
                Ref::Var(place_var),
                Ref::Iri("http://example.org/location".into()), // IRI predicate
                Term::Var(loc_var),
            )),
            Pattern::Bind {
                var: dist_var,
                expr: Expression::Call {
                    func: Function::GeofDistance,
                    args: vec![
                        Expression::Var(loc_var),
                        Expression::Const(FlakeValue::String("POINT(2.35 48.86)".to_string())),
                    ],
                },
            },
            Pattern::Filter(Expression::lt(
                Expression::Var(dist_var),
                Expression::Const(FlakeValue::Long(1000)),
            )),
        ];

        let result = rewrite_map_patterns(patterns, &mock_encoder, &|_| Some(Vec::new()));

        // Should be rewritten - IRI gets encoded via mock_encoder
        assert_eq!(result.len(), 1);
        assert!(matches!(&result[0], Pattern::MapSearch(_)));
    }

    #[test]
    fn test_unknown_iri_skipped() {
        let mut vars = VarRegistry::new();
        let place_var = vars.get_or_insert("?place");
        let loc_var = vars.get_or_insert("?loc");
        let dist_var = vars.get_or_insert("?dist");

        // Build with unknown IRI predicate
        let patterns = vec![
            Pattern::Triple(TriplePattern::new(
                Ref::Var(place_var),
                Ref::Iri("http://unknown.org/prop".into()), // Unknown IRI
                Term::Var(loc_var),
            )),
            Pattern::Bind {
                var: dist_var,
                expr: Expression::Call {
                    func: Function::GeofDistance,
                    args: vec![
                        Expression::Var(loc_var),
                        Expression::Const(FlakeValue::String("POINT(2.35 48.86)".to_string())),
                    ],
                },
            },
            Pattern::Filter(Expression::lt(
                Expression::Var(dist_var),
                Expression::Const(FlakeValue::Long(1000)),
            )),
        ];

        let result = rewrite_map_patterns(patterns.clone(), &mock_encoder, &|_| Some(Vec::new()));

        // Should be unchanged - unknown IRI can't be encoded
        assert_eq!(result.len(), 3);
    }

    #[test]
    fn test_nested_in_optional() {
        let mut vars = VarRegistry::new();
        let place_var = vars.get_or_insert("?place");
        let loc_var = vars.get_or_insert("?loc");
        let dist_var = vars.get_or_insert("?dist");

        let pred_sid = Sid::new(1, "location");

        // Build pattern inside Optional
        let inner_patterns = vec![
            Pattern::Triple(TriplePattern::new(
                Ref::Var(place_var),
                Ref::Sid(pred_sid.clone()),
                Term::Var(loc_var),
            )),
            Pattern::Bind {
                var: dist_var,
                expr: Expression::Call {
                    func: Function::GeofDistance,
                    args: vec![
                        Expression::Var(loc_var),
                        Expression::Const(FlakeValue::String("POINT(2.35 48.86)".to_string())),
                    ],
                },
            },
            Pattern::Filter(Expression::lt(
                Expression::Var(dist_var),
                Expression::Const(FlakeValue::Long(1000)),
            )),
        ];

        let patterns = vec![Pattern::Optional(inner_patterns)];

        let result = rewrite_map_patterns(patterns, &mock_encoder, &|_| Some(Vec::new()));

        // Should have one Optional containing one map search
        assert_eq!(result.len(), 1);
        match &result[0] {
            Pattern::Optional(inner) => {
                assert_eq!(inner.len(), 1);
                assert!(matches!(&inner[0], Pattern::MapSearch(_)));
            }
            _ => panic!("Expected Optional pattern"),
        }
    }

    /// Each `GRAPH` block is rewritten by its own graph's index, not the
    /// query's: a block whose graph's index does not cover its `t` keeps its
    /// patterns, beside one whose does, and whatever it is nested in.
    #[test]
    fn a_graph_block_is_rewritten_only_where_its_own_index_covers_it() {
        let mut vars = VarRegistry::new();
        let mut near = |place: &str, loc: &str, dist: &str| {
            let (place, loc, dist) = (
                vars.get_or_insert(place),
                vars.get_or_insert(loc),
                vars.get_or_insert(dist),
            );
            vec![
                Pattern::Triple(TriplePattern::new(
                    Ref::Var(place),
                    Ref::Sid(Sid::new(1, "location")),
                    Term::Var(loc),
                )),
                Pattern::Bind {
                    var: dist,
                    expr: Expression::Call {
                        func: Function::GeofDistance,
                        args: vec![
                            Expression::Var(loc),
                            Expression::Const(FlakeValue::String("POINT(2.35 48.86)".to_string())),
                        ],
                    },
                },
                Pattern::Filter(Expression::lt(
                    Expression::Var(dist),
                    Expression::Const(FlakeValue::Long(1000)),
                )),
            ]
        };
        let graph = |name: &str, patterns| Pattern::Graph {
            name: GraphName::Iri(name.into()),
            patterns,
        };
        let mut patterns = near("?a", "?al", "?ad");
        patterns.push(graph("covered", near("?b", "?bl", "?bd")));
        patterns.push(graph("uncovered", near("?c", "?cl", "?cd")));
        patterns.push(graph(
            "covered",
            vec![graph("uncovered", near("?d", "?dl", "?dd"))],
        ));

        let rewritten = rewrite_map_patterns(patterns, &mock_encoder, &|scope| match scope {
            Some(GraphName::Iri(iri)) if iri.as_ref() == "uncovered" => None,
            _ => Some(Vec::new()),
        });

        let searches = |patterns: &[Pattern]| match patterns {
            [Pattern::MapSearch(_)] => true,
            [Pattern::Triple(_), Pattern::Bind { .. }, Pattern::Filter(_)] => false,
            other => panic!("neither rewritten nor as written: {other:?}"),
        };
        let mut blocks = Vec::new();
        let mut own = Vec::new();
        for pattern in rewritten {
            match pattern {
                Pattern::Graph { patterns, .. } => blocks.push(patterns),
                other => own.push(other),
            }
        }
        assert!(searches(&own), "the query's own scope is covered");
        assert!(searches(&blocks[0]), "a covered graph");
        assert!(!searches(&blocks[1]), "an uncovered graph");
        let [Pattern::Graph { patterns, .. }] = blocks[2].as_slice() else {
            panic!("a nested block: {:?}", blocks[2]);
        };
        assert!(!searches(patterns), "an uncovered graph in a covered one");
    }
}
