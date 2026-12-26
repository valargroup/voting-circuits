//! Checks of the plain Rust against the real Bonsai crate: `zpq-blake2-160` 0.4.0, which Zcash
//! PQ outputs use, and 0.5.0-alpha.1.

#[allow(dead_code)]
mod support;

use bonsai_vote::{commitment, vote_nk};
use support::{made_up_key, made_up_secrets, Mode};

/// `made_up_key` checks leaf 0 and the public key against 0.5.0-alpha.1.
#[test]
fn keys_match_both_versions_of_the_real_crate() {
    for tag in [1, 2] {
        for (mode, mode_040) in [
            (Mode::Regular, zpq_blake2_160::KeyMode::Regular),
            (Mode::Custody, zpq_blake2_160::KeyMode::Custody),
        ] {
            let (mut secret, public_seed) = made_up_secrets(tag);
            let real = zpq_blake2_160::SigningKey::from_seed(mode_040, &mut secret, public_seed);
            assert_eq!(made_up_key(tag, mode).public_key, real.public_key());
        }
    }
}

/// From Python's `hashlib.blake2s(round_id || public_key || sk_seed, person=b"ZVoteNk1")`, for
/// round_id = a0 a1 .. bf and public_key byte i = 0x40 + 3i.
#[test]
fn vote_nk_matches_hashlib() {
    let round_id = core::array::from_fn(|i| 0xa0 + i as u8);
    let public_key = core::array::from_fn(|i| 0x40 + 3 * i as u8);
    let sk_seed = hex::decode("13e8b1b5c1166705603e064cbb49320c65de302d").unwrap();
    assert_eq!(
        hex::encode(vote_nk(round_id, public_key, sk_seed.try_into().unwrap())),
        "e03b28ac28d94ef0d9a19f73ed187f4f8ab6c57172dab3c59d3dccff29a67467"
    );
}

/// The worked example of a single-key Bonsai address.
#[test]
fn commitment_of_the_worked_example() {
    let public_key = hex::decode(
        "c7dafd90b356690c2fc2e5f89bbe5174172acde077a719deace0852d8a65eec1bbb72d4c40759d07",
    )
    .unwrap()
    .try_into()
    .unwrap();
    assert_eq!(
        hex::encode(commitment(public_key)),
        "40ea1dc25507b3479d9b268a47f3fd5b69abab599f6291780fb799d9ea5f1303"
    );
}
