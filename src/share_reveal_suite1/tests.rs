//! ZKP3' MockProver and real-proof tests.

use voting_crypto_deps::halo2_proofs::dev::MockProver;
use voting_crypto_deps::pasta_curves::{arithmetic::CurveAffine, pallas};

use super::{
    build_share_reveal, create_share_reveal_proof, verify_share_reveal_proof, Instance,
    ShareRevealBundle, K,
};
use crate::{
    gadgets::elgamal::spend_auth_g_affine,
    group::{Curve, GroupEncoding},
    suite1::{ct_digest, ct_digest_field},
    vote_proof_suite1::share_commitment,
    VOTE_COMM_TREE_DEPTH,
};

const SHARE_INDEX: usize = 2;

fn p521_point(scalar: u64) -> [u8; 67] {
    use p521::elliptic_curve::sec1::ToEncodedPoint;
    let point = (p521::ProjectivePoint::GENERATOR * p521::Scalar::from_u64(scalar)).to_affine();
    point.to_encoded_point(true).as_bytes().try_into().unwrap()
}

/// Reveals share 2 of 16 shares with distinct commitments and ciphertexts.
fn fixture() -> ShareRevealBundle {
    let commitments: [pallas::Affine; 16] = core::array::from_fn(|i| {
        (spend_auth_g_affine() * pallas::Scalar::from(i as u64 + 1)).to_affine()
    });
    let ciphertexts: [([u8; 67], [u8; 67]); 16] =
        core::array::from_fn(|i| (p521_point(2 * i as u64 + 1), p521_point(2 * i as u64 + 2)));
    let blinds: [pallas::Base; 16] = core::array::from_fn(|i| pallas::Base::from(1_001 + i as u64));
    let share_comms = core::array::from_fn(|i| {
        let p = commitments[i].coordinates().unwrap();
        let (a, b) = &ciphertexts[i];
        share_commitment(blinds[i], *p.x(), *p.y(), ct_digest_field(&ct_digest(a, b)))
    });
    let (a, b) = &ciphertexts[SHARE_INDEX];
    build_share_reveal(
        [pallas::Base::zero(); VOTE_COMM_TREE_DEPTH],
        5,
        share_comms,
        blinds[SHARE_INDEX],
        &commitments[SHARE_INDEX].to_bytes(),
        a,
        b,
        SHARE_INDEX as u32,
        pallas::Base::from(3),
        pallas::Base::from(1),
        pallas::Base::from(999),
    )
    .unwrap()
}

fn mock_verifies(bundle: &ShareRevealBundle, instance: &Instance) -> bool {
    MockProver::run(K, &bundle.circuit, vec![instance.to_halo2_instance()])
        .unwrap()
        .verify()
        .is_ok()
}

#[test]
#[ignore = "long-running Halo2 circuit test; run with `cargo test -- --ignored`"]
fn honest_reveal_passes() {
    let bundle = fixture();
    assert!(mock_verifies(&bundle, &bundle.instance));
}

#[test]
#[ignore = "long-running Halo2 circuit test; run with `cargo test -- --ignored`"]
fn wrong_ct_digest_fails() {
    let bundle = fixture();
    let mut instance = bundle.instance.clone();
    instance.ct_digest += pallas::Base::one();
    assert!(!mock_verifies(&bundle, &instance));
}

#[test]
#[ignore = "long-running Halo2 circuit test; run with `cargo test -- --ignored`"]
fn wrong_commitment_fails() {
    let bundle = fixture();
    let p = (spend_auth_g_affine() * pallas::Scalar::from(SHARE_INDEX as u64 + 2)).to_affine();
    let p = p.coordinates().unwrap();
    let mut instance = bundle.instance.clone();
    instance.commitment_x = *p.x();
    instance.commitment_y = *p.y();
    assert!(!mock_verifies(&bundle, &instance));
}

#[test]
#[ignore = "expensive keygen and proof; run with `cargo test -- --ignored`"]
fn real_proof_roundtrip() {
    let ShareRevealBundle { circuit, instance } = fixture();
    let proof = create_share_reveal_proof(circuit, &instance).unwrap();
    verify_share_reveal_proof(&proof, &instance).unwrap();

    let mut wrong_round = instance;
    wrong_round.voting_round_id += pallas::Base::one();
    assert!(verify_share_reveal_proof(&proof, &wrong_round).is_err());
}
