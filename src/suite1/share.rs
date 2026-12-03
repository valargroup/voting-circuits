//! Per-share suite 1 values the phone derives (`docs/suite1.md` section 2).
//!
//! `extra` keeps the standard and single-share layouts from ever reusing
//! `rho` or `r`.

use voting_crypto_deps::orchard::keys::SpendingKey;
use voting_crypto_deps::pasta_curves::pallas;

use super::encoding::{
    ct_digest, encode_p521_point, to_scalar_n, to_scalar_q, P521_POINT_BYTES, SUITE_ID,
};
use super::value_commit_r_affine;
use crate::{
    domain_tags::{VOTE_PRF_DOMAIN_P521_R_HI, VOTE_PRF_DOMAIN_P521_R_LO, VOTE_PRF_DOMAIN_RHO},
    ff::Field,
    gadgets::elgamal::spend_auth_g_affine,
    group::{Curve, Group, GroupEncoding},
    vote_proof::vote_share_prf,
};

/// Suite 1 values for one share, derived deterministically from the vote's secrets.
#[derive(Clone, Debug)]
pub struct Suite1Share {
    /// Plaintext share value `v_i`, in ballots.
    pub value: u32,
    /// Pallas commitment randomness `rho_i`.
    pub rho: pallas::Scalar,
    /// P-521 encryption randomness `r_i`.
    pub r: p521::Scalar,
    /// Compressed `P_i`, the on-chain `share_commitment`.
    pub commitment: [u8; 32],
    /// SEC1 compressed `A_i`.
    pub a: [u8; P521_POINT_BYTES],
    /// SEC1 compressed `B_i`.
    pub b: [u8; P521_POINT_BYTES],
    /// `ct_digest_i` over `(A_i, B_i)`.
    pub ct_digest: [u8; 32],
    /// Retry counter that produced these values.
    pub attempt: u32,
}

/// The suite 0 PRF inputs that identify one vote.
#[derive(Clone, Copy, Debug)]
pub(crate) struct VotePrfKey<'a> {
    pub(crate) sk: &'a SpendingKey,
    pub(crate) round_id: pallas::Base,
    pub(crate) proposal_id: u64,
    pub(crate) van_commitment: pallas::Base,
}

/// Derives share `share_index` with value `value` under the round key `Y'`,
/// retrying as `docs/suite1.md` section 2 requires.
pub(crate) fn derive_share(
    key: VotePrfKey<'_>,
    share_index: u8,
    vote_decision: u32,
    round_key: &p521::AffinePoint,
    round_key_bytes: &[u8; P521_POINT_BYTES],
    single_share: bool,
    value: u32,
) -> Suite1Share {
    let v_pallas = pallas::Scalar::from(u64::from(value));
    let v_p521 = p521::Scalar::from_u64(u64::from(value));
    let g_p521 = p521::ProjectivePoint::GENERATOR;
    let y = p521::ProjectivePoint::from(*round_key);

    for attempt in 0u32.. {
        let mut extra = Vec::with_capacity(4 + 4 + P521_POINT_BYTES + 1 + 4 + 4);
        extra.extend_from_slice(&SUITE_ID.to_le_bytes());
        extra.extend_from_slice(&vote_decision.to_le_bytes());
        extra.extend_from_slice(round_key_bytes);
        extra.push(u8::from(single_share));
        extra.extend_from_slice(&value.to_le_bytes());
        extra.extend_from_slice(&attempt.to_le_bytes());
        let prf = |domain| {
            vote_share_prf(
                key.sk,
                domain,
                key.round_id,
                key.proposal_id,
                key.van_commitment,
                share_index,
                &extra,
            )
        };

        let rho = to_scalar_q(&prf(VOTE_PRF_DOMAIN_RHO));
        let mut wide = [0u8; 128];
        wide[..64].copy_from_slice(&prf(VOTE_PRF_DOMAIN_P521_R_LO));
        wide[64..].copy_from_slice(&prf(VOTE_PRF_DOMAIN_P521_R_HI));
        let r = to_scalar_n(&wide);

        let p = spend_auth_g_affine() * v_pallas + value_commit_r_affine() * rho;
        let a = (g_p521 * r).to_affine();
        let b = (g_p521 * v_p521 + y * r).to_affine();
        // `r != 0` already excludes an identity `A`.
        if bool::from(rho.is_zero() | r.is_zero() | p.is_identity() | b.is_identity()) {
            continue;
        }

        let a = encode_p521_point(&a);
        let b = encode_p521_point(&b);
        return Suite1Share {
            value,
            rho,
            r,
            commitment: p.to_affine().to_bytes(),
            a,
            b,
            ct_digest: ct_digest(&a, &b),
            attempt,
        };
    }
    unreachable!("a 32-bit attempt counter cannot be exhausted in practice")
}
