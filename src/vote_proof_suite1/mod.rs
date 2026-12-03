//! ZKP2', the suite 1 vote proof (`docs/suite1.md` section 3). See [`Circuit`].

mod builder;
mod circuit;
mod prove;
#[cfg(test)]
mod tests;

pub use crate::vote_proof::VoteProofBuildError;
pub use builder::{build_vote_proof, VoteProofBundle};
pub use circuit::{share_commitment, Circuit, Instance, K};
pub use prove::{verify_vote_proof, vote_proof_cached_keys, warm_vote_proof_keys, VoteProofKeys};
