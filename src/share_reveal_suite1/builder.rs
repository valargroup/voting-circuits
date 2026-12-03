//! ZKP3' builder.

use voting_crypto_deps::halo2_proofs::circuit::Value;
use voting_crypto_deps::pasta_curves::pallas;

use super::circuit::{Circuit, Instance};
use crate::{
    gadgets::vote_commitment::vote_commitment_hash, params::VOTE_COMM_TREE_DEPTH,
    share_reveal::share_nullifier_hash, shares_hash_from_comms, suite1::P521_POINT_BYTES,
    vote_proof::vote_comm_tree_root,
};

/// ZKP3' circuit, with every witness populated, and its public inputs.
#[derive(Clone, Debug)]
pub struct ShareRevealBundle {
    pub circuit: Circuit,
    pub instance: Instance,
}

/// Builds the ZKP3' circuit and instance that reveal share `share_index`.
///
/// `share_comms` and `primary_blind` are the vote's
/// [`crate::vote_proof_suite1::VoteProofBundle::share_comms`] and
/// `share_blinds[share_index]`, passed unchanged. `commitment`, `a` and `b`
/// are the revealed share's `P`, `A` and `B`. `proposal_id`, `vote_decision`,
/// `voting_round_id` and the tree witness are authenticated session
/// parameters. Returns `None` if `commitment` is not a canonical
/// non-identity point.
pub fn build_share_reveal(
    merkle_auth_path: [pallas::Base; VOTE_COMM_TREE_DEPTH],
    merkle_position: u32,
    share_comms: [pallas::Base; 16],
    primary_blind: pallas::Base,
    commitment: &[u8; 32],
    a: &[u8; P521_POINT_BYTES],
    b: &[u8; P521_POINT_BYTES],
    share_index: u32,
    proposal_id: pallas::Base,
    vote_decision: pallas::Base,
    voting_round_id: pallas::Base,
) -> Option<ShareRevealBundle> {
    let vote_commitment = vote_commitment_hash(
        voting_round_id,
        shares_hash_from_comms(share_comms),
        proposal_id,
        vote_decision,
    );
    let share_index = pallas::Base::from(u64::from(share_index));
    let instance = Instance::from_reveal(
        share_nullifier_hash(vote_commitment, share_index, primary_blind),
        commitment,
        a,
        b,
        proposal_id,
        vote_decision,
        vote_comm_tree_root(vote_commitment, &merkle_auth_path, merkle_position),
        voting_round_id,
    )?;
    let circuit = Circuit {
        base: crate::share_reveal::Circuit {
            vote_comm_tree_path: Value::known(merkle_auth_path),
            vote_comm_tree_position: Value::known(merkle_position),
            share_comms: share_comms.map(Value::known),
            primary_blind: Value::known(primary_blind),
            share_index: Value::known(share_index),
            vote_commitment: Value::known(vote_commitment),
        },
    };
    Some(ShareRevealBundle { circuit, instance })
}
