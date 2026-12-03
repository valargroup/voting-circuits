//! Suite 1: P-521 share encryption behind Pallas share commitments, and the
//! 144-byte bridge proof that ties each share's ciphertext to its commitment
//! (`docs/suite1.md` sections 1, 2 and 5). The encodings are a byte-exact
//! contract checked against the independent oracle in `tools/bridge-oracle`.

mod bridge;
mod encoding;
mod share;
#[cfg(test)]
mod vector_tests;

pub use bridge::{
    prove_bridge, verify_bridge, verify_bridge_bytes, BridgeError, BridgeStatement, BridgeWitness,
    StatementField, BRIDGE_PROOF_BYTES,
};
pub use encoding::{
    ct_digest, ct_digest_field, decode_p521_point, decode_pallas_point, ea_pk_digest,
    P521_POINT_BYTES, PALLAS_POINT_BYTES, SUITE_ID,
};
pub use share::Suite1Share;
pub(crate) use share::{derive_share, VotePrfKey};

use voting_crypto_deps::composition::OrchardFixedBasesFull;
use voting_crypto_deps::halo2_gadgets::ecc::chip::FixedPoint;
use voting_crypto_deps::pasta_curves::pallas;

/// Returns `H_v`, Orchard's `ValueCommitR` fixed base.
pub(crate) fn value_commit_r_affine() -> pallas::Affine {
    OrchardFixedBasesFull::ValueCommitR.generator()
}
