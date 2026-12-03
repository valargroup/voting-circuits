//! ZKP3', the suite 1 share reveal proof (`docs/suite1.md` section 4). See
//! [`Circuit`].

mod builder;
mod circuit;
mod prove;
#[cfg(test)]
mod tests;

pub use builder::{build_share_reveal, ShareRevealBundle};
pub use circuit::{Circuit, Instance, K};
pub use prove::{
    create_share_reveal_proof, share_reveal_cached_keys, verify_share_reveal_proof,
    warm_share_reveal_keys, ShareRevealKeys,
};
