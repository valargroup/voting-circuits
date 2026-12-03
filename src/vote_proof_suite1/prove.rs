//! Halo2 keys, proving and verification for ZKP2'.

use std::{string::String, vec::Vec};

use voting_crypto_deps::halo2_proofs::{
    pasta::EqAffine,
    plonk::{self, keygen_pk, keygen_vk},
    poly::commitment::Params,
};

use super::circuit::{Circuit, Instance, K};
use crate::{
    prove_error::{create_proof_bytes, prepare_commitments, verify_proof_bytes},
    ProveError,
};

/// Params and proving and verifying keys for ZKP2'.
pub type VoteProofKeys = (
    Params<EqAffine>,
    plonk::ProvingKey<EqAffine>,
    plonk::VerifyingKey<EqAffine>,
);

static KEYS: std::sync::OnceLock<Result<VoteProofKeys, String>> = std::sync::OnceLock::new();

static VERIFYING_KEY: std::sync::OnceLock<
    Result<(Params<EqAffine>, plonk::VerifyingKey<EqAffine>), String>,
> = std::sync::OnceLock::new();

/// Returns the process-lifetime params and keys, generating them on first use.
pub fn vote_proof_cached_keys() -> Result<&'static VoteProofKeys, ProveError> {
    match KEYS.get_or_init(|| {
        let params = Params::new(K);
        let empty = Circuit::default();
        keygen_vk(&params, &empty)
            .map_err(ProveError::KeygenVk)
            .and_then(|vk| {
                keygen_pk(&params, vk.clone(), &empty)
                    .map(|pk| (pk, vk))
                    .map_err(ProveError::KeygenPk)
            })
            .map(|(pk, vk)| (params, pk, vk))
            .map_err(|error| error.to_string())
    }) {
        Ok(keys) => Ok(keys),
        Err(error) => Err(ProveError::CachedKeygen(error.clone())),
    }
}

/// Warms the key cache and arms the prepared commitment tables, as
/// [`crate::vote_proof::warm_vote_proof_keys`] does for ZKP2.
pub fn warm_vote_proof_keys() -> Result<(), ProveError> {
    vote_proof_cached_keys().map(|(params, _pk, _vk)| {
        prepare_commitments(params);
    })
}

/// Creates a ZKP2' proof with the cached keys.
pub(super) fn create_vote_proof(
    circuit: Circuit,
    instance: &Instance,
) -> Result<Vec<u8>, ProveError> {
    let (params, pk, _vk) = vote_proof_cached_keys()?;
    create_proof_bytes(params, pk, circuit, &instance.to_halo2_instance())
}

/// Verifies a ZKP2' proof.
///
/// The caller must source `vote_comm_tree_root`, `vote_comm_tree_anchor_height`,
/// `proposal_id` and `voting_round_id` from authenticated chain and round
/// state, as for [`crate::vote_proof::verify_vote_proof`]. ZKP2' has no
/// `ea_pk` input; the chain checks the cast's `ea_pk_digest` against the
/// round instead.
///
/// Verification generates and caches only the params and verifying key, never
/// a proving key.
pub fn verify_vote_proof(proof: &[u8], instance: &Instance) -> Result<(), String> {
    let (params, vk) = VERIFYING_KEY
        .get_or_init(|| {
            let params = Params::new(K);
            keygen_vk(&params, &Circuit::default())
                .map(|vk| (params, vk))
                .map_err(|error| ProveError::KeygenVk(error).to_string())
        })
        .as_ref()
        .map_err(Clone::clone)?;
    verify_proof_bytes(
        "suite 1 vote proof",
        params,
        vk,
        proof,
        &instance.to_halo2_instance(),
    )
}
