//! Protocol domain-separation tag registry.
//!
//! This module is the crate-local source of truth for domain separator
//! constants. It does not define whole hash formulas; the hash-owning
//! modules remain responsible for their preimage layout.
//!
//! ## Encoding rule
//!
//! - Small numeric tags are used when several protocol-internal hashes share
//!   the same Poseidon shape and live in the same commitment tree. These are
//!   encoded as `pallas::Base::from(tag)`.
//! - Short ASCII string tags are used when the preimage should be readable at
//!   the byte level because the hash separates cross-protocol or cross-circuit
//!   replay domains. These are encoded as a zero-padded 32-byte little-endian
//!   integer and parsed as a canonical Pallas base-field element.
//! - Single-byte PRF domain tags are used as byte preimage fields when one
//!   BLAKE2b construction produces several independent vote-proof streams.

use crate::ff::PrimeField;
use voting_crypto_deps::pasta_curves::pallas;

/// Domain tag for Vote Authority Note commitments in the shared vote tree.
pub const DOMAIN_VAN: u64 = 0;

/// Domain tag for vote commitments in the shared vote tree.
pub const DOMAIN_VC: u64 = 1;

/// Blake2b-512 personalization for vote share secret derivation.
///
/// Distinct from Zcash's `"Zcash_ExpandSeed"` personalization to avoid
/// collisions with Zcash key-derivation streams that use similar inputs.
pub const VOTE_PRF_PERSONALIZATION: &[u8; 16] = b"ZcashVote_Expand";

/// PRF domain for vote-proof El Gamal encryption randomness.
pub const VOTE_PRF_DOMAIN_ELGAMAL: u8 = 0x00;
/// PRF domain for vote-proof share commitment blind factors.
pub const VOTE_PRF_DOMAIN_BLIND: u8 = 0x01;
/// PRF domain for vote-proof share-order shuffle seed.
pub const VOTE_PRF_DOMAIN_SHUFFLE: u8 = 0x02;
/// PRF domain for vote-proof remainder distribution weights.
pub const VOTE_PRF_DOMAIN_REMAINDER: u8 = 0x03;
/// PRF domain for single-share vote-proof El Gamal encryption randomness.
pub const VOTE_PRF_DOMAIN_ELGAMAL_SINGLE_SHARE: u8 = 0x04;

/// Blake2s-256 personalization for the Bonsai nullifier key. Used by the `bonsai/` workspace.
pub const BONSAI_NK_PERSONALIZATION: &[u8; 8] = b"ZVoteNk1";

/// Encodes a short ASCII tag as a canonical Pallas base-field element.
///
/// The 31-byte length limit leaves the high byte zero, which makes the
/// little-endian integer strictly smaller than the Pallas base-field modulus
/// for the tags used by this crate.
fn string_domain_tag(tag: &[u8]) -> pallas::Base {
    assert!(
        tag.len() < 32 && tag.is_ascii(),
        "domain tags must be short ASCII strings"
    );
    let mut bytes = [0u8; 32];
    bytes[..tag.len()].copy_from_slice(tag);
    pallas::Base::from_repr(bytes).expect("short ASCII tag is canonical")
}

/// Domain tag for ZKP #2 VAN nullifiers.
pub fn vote_authority_spend() -> pallas::Base {
    string_domain_tag(b"vote authority spend")
}

/// Domain tag for ZKP #1 governance alternate-nullifier domains.
pub fn governance_authorization() -> pallas::Base {
    string_domain_tag(b"governance authorization")
}

/// Domain tag for ZKP #3 share nullifiers.
pub fn share_spend() -> pallas::Base {
    string_domain_tag(b"share spend")
}

/// Domain tag for a leaf of a round's Bonsai address list. Used by the `bonsai/` workspace.
pub fn bonsai_address_list_leaf() -> pallas::Base {
    string_domain_tag(b"bonsai address list leaf")
}

/// Domain tag for Bonsai governance nullifiers. Used by the `bonsai/` workspace.
pub fn bonsai_governance_nullifier() -> pallas::Base {
    string_domain_tag(b"bonsai governance nullifier")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ff::PrimeField;

    fn assert_string_tag(name: &str, actual: pallas::Base, expected_prefix: &[u8]) {
        let mut expected = [0u8; 32];
        expected[..expected_prefix.len()].copy_from_slice(expected_prefix);
        assert_eq!(
            actual.to_repr(),
            expected,
            "{name} domain tag must remain a zero-padded ASCII field element"
        );
    }

    #[test]
    fn numeric_domain_tag_values_are_pinned() {
        assert_eq!(DOMAIN_VAN, 0);
        assert_eq!(DOMAIN_VC, 1);
        assert_eq!(pallas::Base::from(DOMAIN_VAN), pallas::Base::zero());
        assert_eq!(pallas::Base::from(DOMAIN_VC), pallas::Base::one());
    }

    #[test]
    fn string_domain_tag_values_are_pinned() {
        assert_string_tag(
            "vote authority spend",
            vote_authority_spend(),
            b"vote authority spend",
        );
        assert_string_tag(
            "governance authorization",
            governance_authorization(),
            b"governance authorization",
        );
        assert_string_tag("share spend", share_spend(), b"share spend");
        assert_string_tag(
            "bonsai address list leaf",
            bonsai_address_list_leaf(),
            b"bonsai address list leaf",
        );
        assert_string_tag(
            "bonsai governance nullifier",
            bonsai_governance_nullifier(),
            b"bonsai governance nullifier",
        );
    }

    #[test]
    fn vote_prf_domain_values_are_pinned() {
        assert_eq!(VOTE_PRF_PERSONALIZATION, b"ZcashVote_Expand");
        assert_eq!(VOTE_PRF_DOMAIN_ELGAMAL, 0x00);
        assert_eq!(VOTE_PRF_DOMAIN_BLIND, 0x01);
        assert_eq!(VOTE_PRF_DOMAIN_SHUFFLE, 0x02);
        assert_eq!(VOTE_PRF_DOMAIN_REMAINDER, 0x03);
        assert_eq!(VOTE_PRF_DOMAIN_ELGAMAL_SINGLE_SHARE, 0x04);
    }

    #[test]
    fn bonsai_nk_personalization_is_pinned() {
        assert_eq!(BONSAI_NK_PERSONALIZATION, b"ZVoteNk1");
    }

    #[test]
    fn protocol_domain_tags_are_distinct() {
        let tags = [
            ("van commitment", pallas::Base::from(DOMAIN_VAN)),
            ("vote commitment", pallas::Base::from(DOMAIN_VC)),
            ("vote authority spend", vote_authority_spend()),
            ("governance authorization", governance_authorization()),
            ("share spend", share_spend()),
            ("bonsai address list leaf", bonsai_address_list_leaf()),
            ("bonsai governance nullifier", bonsai_governance_nullifier()),
        ];

        for (i, (left_name, left)) in tags.iter().enumerate() {
            for (right_name, right) in tags.iter().skip(i + 1) {
                assert_ne!(
                    left, right,
                    "domain tags must be distinct: {left_name} and {right_name}"
                );
            }
        }
    }

    #[test]
    fn vote_prf_domains_are_distinct() {
        let domains = [
            ("elgamal", VOTE_PRF_DOMAIN_ELGAMAL),
            ("blind", VOTE_PRF_DOMAIN_BLIND),
            ("shuffle", VOTE_PRF_DOMAIN_SHUFFLE),
            ("remainder", VOTE_PRF_DOMAIN_REMAINDER),
            ("single-share elgamal", VOTE_PRF_DOMAIN_ELGAMAL_SINGLE_SHARE),
        ];

        for (i, (left_name, left)) in domains.iter().enumerate() {
            for (right_name, right) in domains.iter().skip(i + 1) {
                assert_ne!(
                    left, right,
                    "vote PRF domains must be distinct: {left_name} and {right_name}"
                );
            }
        }
    }
}
