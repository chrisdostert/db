//! The key two sides of an inner join meet on.

use crate::binding::Binding;
use crate::error::Result;
use crate::group_aggregate::{
    binding_to_group_key_normalized, binding_to_group_key_owned, GroupKeyOwned,
};
use crate::object_binding::{canonical_iri_id, IriId, TermDicts};

/// A join key that compares equal whether a ref was delivered as `EncodedSid`
/// or as a materialised `Sid`.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum JoinKey {
    /// A resolved subject id, local to one ledger's store.
    Ref(u64),
    /// A literal, or a ref that resolves to no subject id.
    Other(GroupKeyOwned),
}

/// `binding`'s inner-join key, or `None` for an unbound or poisoned binding,
/// which an inner join on it never matches. An encoded literal that cannot be
/// decoded fails the join closed.
///
/// IRIs key by [`canonical_iri_id`], the rule every equality surface shares: an
/// IRI the scan reached as a predicate (`EncodedPid`) keys by its subject id when
/// it is also a subject, so it joins the same IRI met as a subject or object.
pub(crate) fn inner_join_key(
    binding: &Binding,
    dicts: Option<TermDicts<'_>>,
    gv: Option<&fluree_db_binary_index::TermView>,
) -> Result<Option<JoinKey>> {
    Ok(Some(match binding {
        Binding::Unbound | Binding::Poisoned => return Ok(None),
        Binding::EncodedSid { s_id, .. } => JoinKey::Ref(*s_id),
        Binding::Sid { .. }
        | Binding::IriMatch { .. }
        | Binding::Iri(_)
        | Binding::EncodedPid { .. } => match dicts.and_then(|d| canonical_iri_id(binding, d)) {
            Some(IriId::Subject(s_id)) => JoinKey::Ref(s_id),
            Some(IriId::Predicate(p_id)) => {
                JoinKey::Other(binding_to_group_key_owned(&Binding::EncodedPid { p_id }))
            }
            None => JoinKey::Other(binding_to_group_key_owned(binding)),
        },
        // Decoded literals normalize to their encoded form, so they key
        // identically to late-materialized scan output.
        other => JoinKey::Other(binding_to_group_key_normalized(other, dicts, gv)?),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fluree_db_core::{FlakeValue, Sid};

    #[test]
    fn unbound_and_poisoned_bindings_have_no_key() {
        for binding in [Binding::Unbound, Binding::Poisoned] {
            assert!(inner_join_key(&binding, None, None).unwrap().is_none());
        }
        let one = Binding::lit(FlakeValue::Long(1), Sid::new(2, "long"));
        assert!(inner_join_key(&one, None, None).unwrap().is_some());
    }
}
