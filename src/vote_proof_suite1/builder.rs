//! ZKP2' builder: derives every suite 1 share value and proves the vote.

use std::vec::Vec;

use voting_crypto_deps::halo2_proofs::circuit::Value;
use voting_crypto_deps::orchard::keys::SpendingKey;
use voting_crypto_deps::pasta_curves::{arithmetic::CurveAffine, pallas};

use super::{
    circuit::{share_commitment, Circuit, Instance},
    prove::create_vote_proof,
};
use crate::{
    gadgets::vote_commitment::vote_commitment_hash,
    group::GroupEncoding,
    params::VOTE_COMM_TREE_DEPTH,
    shares_hash_from_comms,
    suite1::{
        ct_digest_field, decode_p521_point, derive_share, Suite1Share, VotePrfKey, P521_POINT_BYTES,
    },
    vote_proof::{
        derive_share_blind, prepare_vote, randomized_voting_key, vote_comm_tree_root, PreparedVote,
        VoteProofBuildError,
    },
};

/// Result of building a ZKP2' proof.
#[derive(Debug)]
pub struct VoteProofBundle {
    /// Serialized Halo2 proof bytes.
    pub proof: Vec<u8>,
    /// Public inputs for the proof.
    pub instance: Instance,
    /// Compressed `r_vpk` for the cast signature.
    pub r_vpk_bytes: [u8; 32],
    /// Each share's commitment, ciphertext and randomness, by share index.
    pub shares: [Suite1Share; 16],
    /// Each share's commitment blind factor.
    pub share_blinds: [pallas::Base; 16],
    /// Each share's `Poseidon(blind, P.x, P.y, ct_digest)`.
    pub share_comms: [pallas::Base; 16],
    /// `Poseidon(share_comms)`, bound only through `instance.vote_commitment`.
    pub shares_hash: pallas::Base,
}

/// Builds a ZKP2' proof for one vote.
///
/// The arguments and caller contract match
/// [`crate::vote_proof::build_vote_proof_from_delegation`], except that the
/// round key `Y'` replaces `ea_pk` and is passed as its 67-byte SEC1 encoding.
/// The caller must check `round_key` against the authenticated round key; the
/// circuit does not see it. Every share's `rho`, `r` and blind factor is
/// derived deterministically, so rebuilding the vote yields the same
/// commitments and ciphertexts.
///
/// **Expensive**: K=11 proof generation should run in release mode.
pub fn build_vote_proof(
    sk: &SpendingKey,
    address_index: u32,
    total_note_value: u64,
    van_comm_rand: pallas::Base,
    voting_round_id: pallas::Base,
    vote_comm_tree_path: [pallas::Base; VOTE_COMM_TREE_DEPTH],
    vote_comm_tree_position: u32,
    anchor_height: u32,
    proposal_id: u32,
    vote_decision: u32,
    round_key: &[u8; P521_POINT_BYTES],
    alpha_v: pallas::Scalar,
    proposal_authority_old: u64,
    single_share: bool,
) -> Result<VoteProofBundle, VoteProofBuildError> {
    let (circuit, mut bundle) = assemble(
        sk,
        address_index,
        total_note_value,
        van_comm_rand,
        voting_round_id,
        vote_comm_tree_path,
        vote_comm_tree_position,
        anchor_height,
        proposal_id,
        vote_decision,
        round_key,
        alpha_v,
        proposal_authority_old,
        single_share,
    )?;
    bundle.proof = create_vote_proof(circuit, &bundle.instance)?;
    Ok(bundle)
}

/// Derives the circuit witnesses and the bundle, without the proof.
pub(super) fn assemble(
    sk: &SpendingKey,
    address_index: u32,
    total_note_value: u64,
    van_comm_rand: pallas::Base,
    voting_round_id: pallas::Base,
    vote_comm_tree_path: [pallas::Base; VOTE_COMM_TREE_DEPTH],
    vote_comm_tree_position: u32,
    anchor_height: u32,
    proposal_id: u32,
    vote_decision: u32,
    round_key: &[u8; P521_POINT_BYTES],
    alpha_v: pallas::Scalar,
    proposal_authority_old: u64,
    single_share: bool,
) -> Result<(Circuit, VoteProofBundle), VoteProofBuildError> {
    let round_key_point =
        decode_p521_point(round_key).ok_or(VoteProofBuildError::InvalidRoundKey)?;
    let prepared: PreparedVote = prepare_vote(
        sk,
        address_index,
        total_note_value,
        van_comm_rand,
        voting_round_id,
        proposal_id.into(),
        proposal_authority_old,
        single_share,
    )?;

    let prf_key = VotePrfKey {
        sk,
        round_id: voting_round_id,
        proposal_id: proposal_id.into(),
        van_commitment: prepared.vote_authority_note_old,
    };
    let shares: [Suite1Share; 16] = core::array::from_fn(|i| {
        derive_share(
            prf_key,
            i as u8,
            vote_decision,
            &round_key_point,
            round_key,
            single_share,
            u32::try_from(prepared.shares[i]).expect("shares are below 2^30"),
        )
    });
    let share_blinds: [pallas::Base; 16] = core::array::from_fn(|i| {
        derive_share_blind(
            sk,
            voting_round_id,
            proposal_id.into(),
            prepared.vote_authority_note_old,
            i as u8,
        )
    });
    let ct_digests = shares
        .each_ref()
        .map(|share| ct_digest_field(&share.ct_digest));
    let share_comms: [pallas::Base; 16] = core::array::from_fn(|i| {
        let p = pallas::Affine::from_bytes(&shares[i].commitment)
            .expect("derive_share encodes a valid point");
        let p = p.coordinates().expect("derive_share retries an identity P");
        share_commitment(share_blinds[i], *p.x(), *p.y(), ct_digests[i])
    });
    let shares_hash = shares_hash_from_comms(share_comms);

    let r_vpk = randomized_voting_key(prepared.vsk, alpha_v)?;
    let r_vpk_coords = r_vpk.coordinates().expect("checked non-identity");
    let proposal_id = pallas::Base::from(u64::from(proposal_id));
    let vote_decision = pallas::Base::from(u64::from(vote_decision));
    let vote_commitment =
        vote_commitment_hash(voting_round_id, shares_hash, proposal_id, vote_decision);

    let mut base = crate::vote_proof::Circuit::with_van_witnesses(
        Value::known(vote_comm_tree_path),
        Value::known(vote_comm_tree_position),
        Value::known(prepared.vpk_g_d),
        Value::known(prepared.vpk_pk_d),
        Value::known(prepared.num_ballots),
        Value::known(prepared.proposal_authority_old),
        Value::known(van_comm_rand),
        Value::known(prepared.vote_authority_note_old),
        Value::known(prepared.vsk),
        Value::known(prepared.rivk_v),
        Value::known(prepared.vsk_nk),
        Value::known(alpha_v),
    );
    base.one_shifted = Value::known(prepared.one_shifted);
    base.shares = prepared
        .shares
        .map(|share| Value::known(pallas::Base::from(share)));
    base.share_blinds = share_blinds.map(Value::known);
    base.vote_decision = Value::known(vote_decision);
    let circuit = Circuit {
        base,
        share_rho: shares.each_ref().map(|share| Value::known(share.rho)),
        ct_digests: ct_digests.map(Value::known),
    };
    let instance = Instance {
        van_nullifier: prepared.van_nullifier,
        r_vpk_x: *r_vpk_coords.x(),
        r_vpk_y: *r_vpk_coords.y(),
        vote_authority_note_new: prepared.vote_authority_note_new,
        vote_commitment,
        vote_comm_tree_root: vote_comm_tree_root(
            prepared.vote_authority_note_old,
            &vote_comm_tree_path,
            vote_comm_tree_position,
        ),
        vote_comm_tree_anchor_height: pallas::Base::from(u64::from(anchor_height)),
        proposal_id,
        voting_round_id,
    };

    let bundle = VoteProofBundle {
        proof: Vec::new(),
        instance,
        r_vpk_bytes: r_vpk.to_bytes(),
        shares,
        share_blinds,
        share_comms,
        shares_hash,
    };
    Ok((circuit, bundle))
}
