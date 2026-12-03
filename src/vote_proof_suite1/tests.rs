//! ZKP2' MockProver and real-proof tests.

use voting_crypto_deps::halo2_proofs::{
    circuit::Value,
    dev::{MockProver, VerifyFailure},
};
use voting_crypto_deps::orchard::keys::SpendingKey;
use voting_crypto_deps::pasta_curves::{arithmetic::CurveAffine, pallas};

use super::{
    build_vote_proof, builder::assemble, share_commitment, verify_vote_proof, Circuit, Instance,
    VoteProofBundle, K,
};
use crate::{
    gadgets::{elgamal::spend_auth_g_affine, vote_commitment::vote_commitment_hash},
    group::{Curve, GroupEncoding},
    shares_hash_from_comms,
    suite1::{ct_digest_field, value_commit_r_affine},
    vote_proof::VoteProofBuildError,
    MAX_PROPOSAL_AUTHORITY, VOTE_COMM_TREE_DEPTH,
};

const PROPOSAL_ID: u32 = 3;
const VOTE_DECISION: u32 = 1;

fn round_key() -> [u8; 67] {
    use p521::elliptic_curve::sec1::ToEncodedPoint;
    let y = (p521::ProjectivePoint::GENERATOR * p521::Scalar::from_u64(99)).to_affine();
    y.to_encoded_point(true).as_bytes().try_into().unwrap()
}

/// Derives a standard-split vote of `ballots` on `proposal_id`.
fn assemble_vote(
    ballots: u64,
    proposal_id: u32,
) -> Result<(Circuit, VoteProofBundle), VoteProofBuildError> {
    assemble(
        &SpendingKey::from_bytes([0x42; 32]).unwrap(),
        1,
        ballots * crate::params::BALLOT_DIVISOR,
        pallas::Base::from(0xDEAD),
        pallas::Base::from(0xCAFE),
        [pallas::Base::zero(); VOTE_COMM_TREE_DEPTH],
        0,
        123,
        proposal_id,
        VOTE_DECISION,
        &round_key(),
        pallas::Scalar::from(7),
        MAX_PROPOSAL_AUTHORITY,
        false,
    )
}

fn fixture() -> (Circuit, VoteProofBundle) {
    assemble_vote(12_345, PROPOSAL_ID).unwrap()
}

/// The public vote commitment over `share_comms`.
fn vote_commitment(bundle: &VoteProofBundle, share_comms: [pallas::Base; 16]) -> pallas::Base {
    vote_commitment_hash(
        bundle.instance.voting_round_id,
        shares_hash_from_comms(share_comms),
        pallas::Base::from(u64::from(PROPOSAL_ID)),
        pallas::Base::from(u64::from(VOTE_DECISION)),
    )
}

/// Witnesses `values` as the shares and recommits the public vote commitment
/// to `P_i = [v_i]SpendAuthG + [rho_i]ValueCommitR`, keeping each share's
/// `rho`, blind and digest.
fn with_shares(circuit: &mut Circuit, bundle: &mut VoteProofBundle, values: [u64; 16]) {
    let share_comms = core::array::from_fn(|i| {
        let share = &bundle.shares[i];
        let p = (spend_auth_g_affine() * pallas::Scalar::from(values[i])
            + value_commit_r_affine() * share.rho)
            .to_affine();
        let p = p.coordinates().unwrap();
        let ct_digest = ct_digest_field(&share.ct_digest);
        share_commitment(bundle.share_blinds[i], *p.x(), *p.y(), ct_digest)
    });
    bundle.instance.vote_commitment = vote_commitment(bundle, share_comms);
    circuit.base.shares = values.map(|value| Value::known(pallas::Base::from(value)));
}

fn mock(circuit: &Circuit, instance: &Instance) -> Result<(), Vec<VerifyFailure>> {
    MockProver::run(K, circuit, vec![instance.to_halo2_instance()])
        .unwrap()
        .verify()
}

/// Regression: `prepare_vote` shifted by `proposal_id` before validating it.
#[test]
fn rejects_proposal_id_past_the_authority_bits() {
    let err = assemble_vote(12_345, 64).unwrap_err();
    assert!(matches!(err, VoteProofBuildError::InvalidProposalId(64)));
}

#[test]
#[ignore = "long-running Halo2 circuit test; run with `cargo test -- --ignored`"]
fn honest_vote_passes() {
    let (circuit, bundle) = fixture();
    assert!(bundle.shares.iter().filter(|s| s.value > 0).count() > 1);
    assert_eq!(mock(&circuit, &bundle.instance), Ok(()));
}

/// Condition 11 commits to the summed shares. Moving a ballot from one share
/// to another keeps the sum, so the vote proves only once the public
/// commitment follows the moved values.
#[test]
#[ignore = "long-running Halo2 circuit test; run with `cargo test -- --ignored`"]
fn moved_ballot_must_match_the_commitment() {
    let (mut circuit, mut bundle) = fixture();
    let mut values = bundle.shares.each_ref().map(|share| u64::from(share.value));
    let from = values.iter().position(|&value| value > 0).unwrap();
    values[from] -= 1;
    values[(from + 1) % 16] += 1;
    circuit.base.shares = values.map(|value| Value::known(pallas::Base::from(value)));
    assert!(mock(&circuit, &bundle.instance).is_err());

    with_shares(&mut circuit, &mut bundle, values);
    assert_eq!(mock(&circuit, &bundle.instance), Ok(()));
}

/// With a consistent sum and commitment, a share of `2^30 - 1` proves and a
/// share of `2^30` does not.
#[test]
#[ignore = "long-running Halo2 circuit test; run with `cargo test -- --ignored`"]
fn share_of_2_pow_30_is_rejected() {
    let limit = 1u64 << 30;
    for (largest, proves) in [(limit - 1, true), (limit, false)] {
        let (mut circuit, mut bundle) = assemble_vote(limit + 1, PROPOSAL_ID).unwrap();
        let mut values = [0u64; 16];
        values[0] = largest;
        values[1] = limit + 1 - largest;
        with_shares(&mut circuit, &mut bundle, values);
        assert_eq!(
            mock(&circuit, &bundle.instance).is_ok(),
            proves,
            "{largest}"
        );
    }
}

/// ZKP2' does not check `ct_digest`: a vote commitment over a digest of no
/// real ciphertext proves, and the bridge rejects that share at reveal.
#[test]
#[ignore = "long-running Halo2 circuit test; run with `cargo test -- --ignored`"]
fn commitment_over_a_bad_digest_proves() {
    let (mut circuit, mut bundle) = fixture();
    let bad_digest = pallas::Base::from(12_345);
    let p = pallas::Affine::from_bytes(&bundle.shares[0].commitment).unwrap();
    let p = p.coordinates().unwrap();
    bundle.share_comms[0] = share_commitment(bundle.share_blinds[0], *p.x(), *p.y(), bad_digest);
    bundle.instance.vote_commitment = vote_commitment(&bundle, bundle.share_comms);
    circuit.ct_digests[0] = Value::known(bad_digest);

    assert_eq!(mock(&circuit, &bundle.instance), Ok(()));
}

#[test]
#[ignore = "long-running Halo2 circuit test; run with `cargo test -- --ignored`"]
fn changed_digest_under_a_fixed_commitment_fails() {
    let (mut circuit, bundle) = fixture();
    let changed = ct_digest_field(&bundle.shares[0].ct_digest) + pallas::Base::one();
    circuit.ct_digests[0] = Value::known(changed);

    assert!(mock(&circuit, &bundle.instance).is_err());
}

#[test]
#[ignore = "expensive keygen and proof; run with `cargo test -- --ignored`"]
fn real_proof_roundtrip() {
    let bundle = build_vote_proof(
        &SpendingKey::from_bytes([0x42; 32]).unwrap(),
        1,
        12_345 * crate::params::BALLOT_DIVISOR,
        pallas::Base::from(0xDEAD),
        pallas::Base::from(0xCAFE),
        [pallas::Base::zero(); VOTE_COMM_TREE_DEPTH],
        0,
        123,
        PROPOSAL_ID,
        VOTE_DECISION,
        &round_key(),
        pallas::Scalar::from(7),
        MAX_PROPOSAL_AUTHORITY,
        false,
    )
    .unwrap();
    verify_vote_proof(&bundle.proof, &bundle.instance).unwrap();

    let mut wrong_round = bundle.instance;
    wrong_round.voting_round_id += pallas::Base::one();
    assert!(verify_vote_proof(&bundle.proof, &wrong_round).is_err());
}
