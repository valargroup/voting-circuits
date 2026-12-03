//! Bridge proof that a P-521 ciphertext encrypts the value a Pallas share
//! commitment opens to (`docs/suite1.md` section 5).
//!
//! The 144-byte proof is a Fiat-Shamir sigma proof of knowledge of
//! `(v, rho, r)` with `P = [v]G_v + [rho]H_v`, `A = [r]G'` and
//! `B = [v]G' + [r]Y'`. The response `z_v` is an integer below `2^239`, which
//! ties the same `v` to both groups. The 30-bit range of `v` comes from
//! ZKP2', not from this proof.

use p521::elliptic_curve::bigint::{Encoding, U256};
use voting_crypto_deps::pasta_curves::pallas;

use super::encoding::{
    ct_digest, decode_p521_point, decode_pallas_point, encode_p521_point, p521_scalar_from_le,
    p521_scalar_to_le, tagged_hash, to_scalar_n, to_scalar_q, P521_POINT_BYTES,
};
use super::value_commit_r_affine;
use crate::{
    ff::PrimeField,
    gadgets::elgamal::spend_auth_g_affine,
    group::{Curve, Group, GroupEncoding},
};

/// Length of a bridge proof.
pub const BRIDGE_PROOF_BYTES: usize = 144;

/// Length of the statement bytes `S`.
const STATEMENT_BYTES: usize = 4 + 32 + 4 + 4 + 32 + 32 + 32 + 3 * P521_POINT_BYTES;

const NONCE_TAG: &[u8] = b"ShieldedVote-Bridge-nonce-v1";
const EXPAND_TAG: &[u8] = b"ShieldedVote-Bridge-expand-v1";
const CHALLENGE_TAG: &[u8] = b"ShieldedVote-Bridge-v1";

/// Public inputs of a bridge proof, taken from authenticated round data and
/// chain state.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BridgeStatement {
    /// Crypto suite of the round.
    pub suite_id: u32,
    /// Voting round id, a canonical Pallas base field encoding.
    pub round_id: [u8; 32],
    /// Proposal the share votes on.
    pub proposal_id: u32,
    /// Decision the share votes for.
    pub vote_decision: u32,
    /// Share nullifier, a canonical Pallas base field encoding.
    pub nullifier: [u8; 32],
    /// Compressed Pallas share commitment `P`.
    pub commitment: [u8; 32],
    /// SEC1 compressed ciphertext component `A`.
    pub a: [u8; P521_POINT_BYTES],
    /// SEC1 compressed ciphertext component `B`.
    pub b: [u8; P521_POINT_BYTES],
    /// SEC1 compressed round key `Y'`.
    pub round_key: [u8; P521_POINT_BYTES],
}

impl BridgeStatement {
    /// Checks every field as [`verify_bridge`] does.
    fn check(&self) -> Result<StatementPoints, BridgeError> {
        check_fields(
            &self.round_id,
            &self.nullifier,
            &self.commitment,
            &self.a,
            &self.b,
            &self.round_key,
        )
    }

    /// Encodes `S`. The `ct_digest` field is computed from `A` and `B`, so a
    /// statement can never carry a digest of other ciphertext bytes.
    fn to_bytes(&self) -> [u8; STATEMENT_BYTES] {
        let mut s = [0u8; STATEMENT_BYTES];
        let parts: [&[u8]; 10] = [
            &self.suite_id.to_le_bytes(),
            &self.round_id,
            &self.proposal_id.to_le_bytes(),
            &self.vote_decision.to_le_bytes(),
            &self.nullifier,
            &ct_digest(&self.a, &self.b),
            &self.commitment,
            &self.a,
            &self.b,
            &self.round_key,
        ];
        let mut offset = 0;
        for part in parts {
            s[offset..offset + part.len()].copy_from_slice(part);
            offset += part.len();
        }
        s
    }
}

/// Secret opening of one share.
#[derive(Clone, Debug)]
pub struct BridgeWitness {
    /// Share value `v`.
    pub value: u32,
    /// Pallas commitment randomness `rho`.
    pub rho: pallas::Scalar,
    /// P-521 encryption randomness `r`.
    pub r: p521::Scalar,
}

/// A statement field that failed validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatementField {
    /// `round_id`.
    RoundId,
    /// `nullifier`.
    Nullifier,
    /// `commitment` (`P`).
    Commitment,
    /// `a` (`A`).
    A,
    /// `b` (`B`).
    B,
    /// `round_key` (`Y'`).
    RoundKey,
}

/// Why a bridge proof was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BridgeError {
    /// The proof is not exactly 144 bytes.
    ProofLength,
    /// A statement field has the wrong length, is non-canonical, is off the
    /// curve or is the identity.
    InvalidField(StatementField),
    /// `z_v >= 2^239`, `z_rho >= q` or `z_r >= n`.
    ResponseOutOfRange,
    /// A recomputed commitment `T`, `U` or `W` is the identity.
    IdentityCommitment,
    /// The recomputed challenge differs from the proof's.
    ChallengeMismatch,
}

impl core::fmt::Display for BridgeError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            BridgeError::ProofLength => {
                write!(f, "bridge proof must be {BRIDGE_PROOF_BYTES} bytes")
            }
            BridgeError::InvalidField(field) => {
                write!(f, "invalid bridge statement field {field:?}")
            }
            BridgeError::ResponseOutOfRange => write!(f, "bridge response out of range"),
            BridgeError::IdentityCommitment => write!(f, "bridge commitment is the identity"),
            BridgeError::ChallengeMismatch => write!(f, "bridge challenge mismatch"),
        }
    }
}

impl std::error::Error for BridgeError {}

/// Hashes the challenge preimage `LP(tag) || S || T || U || W`.
fn challenge(
    s: &[u8; STATEMENT_BYTES],
    t: &pallas::Point,
    u: &p521::AffinePoint,
    w: &p521::AffinePoint,
) -> [u8; 16] {
    let h = tagged_hash(64, CHALLENGE_TAG)
        .update(s)
        .update(&t.to_affine().to_bytes())
        .update(&encode_p521_point(u))
        .update(&encode_p521_point(w))
        .finalize();
    h.as_bytes()[..16].try_into().expect("64-byte hash")
}

/// Proves `statement` from `witness` with deterministic nonces.
///
/// The nonce seed hashes the whole witness and `S`, so the same inputs always
/// give the same proof and any statement change changes every nonce. The
/// `attempt` counter in the seed starts at zero for each proof. A statement
/// field that [`verify_bridge`] would reject returns the same error. The
/// caller must supply a statement whose `commitment`, `a` and `b` match the
/// witness; otherwise the proof fails verification.
pub fn prove_bridge(
    witness: &BridgeWitness,
    statement: &BridgeStatement,
) -> Result<[u8; BRIDGE_PROOF_BYTES], BridgeError> {
    let y = p521::ProjectivePoint::from(statement.check()?.round_key);
    let g = p521::ProjectivePoint::GENERATOR;
    let s = statement.to_bytes();
    let rho_bytes = witness.rho.to_repr();
    let r_bytes = p521_scalar_to_le(&witness.r);

    for attempt in 0u32.. {
        let seed = tagged_hash(64, NONCE_TAG)
            .update(&witness.value.to_le_bytes())
            .update(&rho_bytes)
            .update(&r_bytes)
            .update(&s)
            .update(&attempt.to_le_bytes())
            .finalize();
        let expand = |j: u8, b: u8| -> [u8; 64] {
            *tagged_hash(64, EXPAND_TAG)
                .update(seed.as_bytes())
                .update(&[j, b])
                .finalize()
                .as_array()
        };

        // k_v = LE(E(0, 0)) mod 2^238.
        let mut k_v = [0u8; 32];
        k_v[..30].copy_from_slice(&expand(0, 0)[..30]);
        k_v[29] &= 0x3f;
        let k_rho = to_scalar_q(&expand(1, 0));
        let mut wide = [0u8; 128];
        wide[..64].copy_from_slice(&expand(2, 0));
        wide[64..].copy_from_slice(&expand(2, 1));
        let k_r = to_scalar_n(&wide);

        let t = spend_auth_g_affine() * pallas_scalar(&k_v) + value_commit_r_affine() * k_rho;
        let u = (g * k_r).to_affine();
        let w = (g * p521_scalar(&k_v) + y * k_r).to_affine();
        if bool::from(t.is_identity() | u.is_identity() | w.is_identity()) {
            continue;
        }

        let c = challenge(&s, &t, &u, &w);
        let mut c_wide = [0u8; 32];
        c_wide[..16].copy_from_slice(&c);
        let z_v = U256::from_le_slice(&k_v).wrapping_add(
            &U256::from_le_slice(&c_wide).wrapping_mul(&U256::from_u32(witness.value)),
        );
        let z_rho = k_rho + pallas_scalar(&c_wide) * witness.rho;
        let z_r = k_r + p521_scalar(&c_wide) * witness.r;

        let mut proof = [0u8; BRIDGE_PROOF_BYTES];
        proof[..16].copy_from_slice(&c);
        proof[16..46].copy_from_slice(&z_v.to_le_bytes()[..30]);
        proof[46..78].copy_from_slice(&z_rho.to_repr());
        proof[78..].copy_from_slice(&p521_scalar_to_le(&z_r));
        return Ok(proof);
    }
    unreachable!("a 32-bit attempt counter cannot be exhausted in practice")
}

/// Verifies a bridge proof against a statement, checking in this order: the
/// proof length, the statement fields in `S` order, the response bounds, the
/// recomputed commitments and the challenge.
pub fn verify_bridge(statement: &BridgeStatement, proof: &[u8]) -> Result<(), BridgeError> {
    let proof: &[u8; BRIDGE_PROOF_BYTES] =
        proof.try_into().map_err(|_| BridgeError::ProofLength)?;
    verify_checked(statement, &statement.check()?, proof)
}

/// Verifies the proof's responses and challenge against a checked statement.
fn verify_checked(
    statement: &BridgeStatement,
    points: &StatementPoints,
    proof: &[u8; BRIDGE_PROOF_BYTES],
) -> Result<(), BridgeError> {
    // z_v is parsed once and must be below 2^239; the same integer is then
    // read as a Pallas scalar and as a P-521 scalar.
    let mut z_v = [0u8; 32];
    z_v[..30].copy_from_slice(&proof[16..46]);
    if z_v[29] >= 0x80 {
        return Err(BridgeError::ResponseOutOfRange);
    }
    let z_rho: Option<pallas::Scalar> =
        pallas::Scalar::from_repr(proof[46..78].try_into().expect("32 bytes")).into();
    let z_rho = z_rho.ok_or(BridgeError::ResponseOutOfRange)?;
    let z_r = p521_scalar_from_le(&proof[78..]).ok_or(BridgeError::ResponseOutOfRange)?;

    let mut c = [0u8; 32];
    c[..16].copy_from_slice(&proof[..16]);
    // -[c]X is computed as [(order - c) mod order]X in each group.
    let neg_c_q = -pallas_scalar(&c);
    let neg_c_n = p521_scalar(&c).neg();
    let g = p521::ProjectivePoint::GENERATOR;
    let t = spend_auth_g_affine() * pallas_scalar(&z_v)
        + value_commit_r_affine() * z_rho
        + points.commitment * neg_c_q;
    let u = (g * z_r + p521::ProjectivePoint::from(points.a) * neg_c_n).to_affine();
    let w = (g * p521_scalar(&z_v)
        + p521::ProjectivePoint::from(points.round_key) * z_r
        + p521::ProjectivePoint::from(points.b) * neg_c_n)
        .to_affine();
    if bool::from(t.is_identity() | u.is_identity() | w.is_identity()) {
        return Err(BridgeError::IdentityCommitment);
    }

    if challenge(&statement.to_bytes(), &t, &u, &w) != proof[..16] {
        return Err(BridgeError::ChallengeMismatch);
    }
    Ok(())
}

/// Byte-level entry point for FFI callers, with the same checks and errors
/// as [`verify_bridge`].
///
/// `round_id` and `nullifier` are 32-byte canonical Pallas base field
/// encodings, `commitment` is a 32-byte compressed Pallas point, and `a`, `b`
/// and `round_key` are 67-byte SEC1 compressed P-521 points.
pub fn verify_bridge_bytes(
    suite_id: u32,
    round_id: &[u8],
    proposal_id: u32,
    vote_decision: u32,
    nullifier: &[u8],
    commitment: &[u8],
    a: &[u8],
    b: &[u8],
    round_key: &[u8],
    proof: &[u8],
) -> Result<(), BridgeError> {
    let proof: &[u8; BRIDGE_PROOF_BYTES] =
        proof.try_into().map_err(|_| BridgeError::ProofLength)?;
    let points = check_fields(round_id, nullifier, commitment, a, b, round_key)?;
    let checked = "check_fields checked the length";
    let statement = BridgeStatement {
        suite_id,
        round_id: round_id.try_into().expect(checked),
        proposal_id,
        vote_decision,
        nullifier: nullifier.try_into().expect(checked),
        commitment: commitment.try_into().expect(checked),
        a: a.try_into().expect(checked),
        b: b.try_into().expect(checked),
        round_key: round_key.try_into().expect(checked),
    };
    verify_checked(&statement, &points, proof)
}

/// A statement's decoded points.
struct StatementPoints {
    commitment: pallas::Affine,
    a: p521::AffinePoint,
    b: p521::AffinePoint,
    round_key: p521::AffinePoint,
}

/// Checks each statement field's length and encoding together, in `S` order:
/// canonical `round_id` and `nullifier`, then strictly decoded points.
fn check_fields(
    round_id: &[u8],
    nullifier: &[u8],
    commitment: &[u8],
    a: &[u8],
    b: &[u8],
    round_key: &[u8],
) -> Result<StatementPoints, BridgeError> {
    let invalid = BridgeError::InvalidField;
    let canonical = |bytes: &[u8]| {
        <[u8; 32]>::try_from(bytes)
            .is_ok_and(|bytes| pallas::Base::from_repr(bytes).is_some().into())
    };
    if !canonical(round_id) {
        return Err(invalid(StatementField::RoundId));
    }
    if !canonical(nullifier) {
        return Err(invalid(StatementField::Nullifier));
    }
    Ok(StatementPoints {
        commitment: decode_pallas_point(commitment).ok_or(invalid(StatementField::Commitment))?,
        a: decode_p521_point(a).ok_or(invalid(StatementField::A))?,
        b: decode_p521_point(b).ok_or(invalid(StatementField::B))?,
        round_key: decode_p521_point(round_key).ok_or(invalid(StatementField::RoundKey))?,
    })
}

/// Reads a 32-byte little-endian integer below `2^239` as a Pallas scalar.
fn pallas_scalar(le: &[u8; 32]) -> pallas::Scalar {
    pallas::Scalar::from_repr(*le).expect("value below 2^239 < q")
}

/// Reads a 32-byte little-endian integer below `2^239` as a P-521 scalar.
fn p521_scalar(le: &[u8; 32]) -> p521::Scalar {
    p521_scalar_from_le(le).expect("value below 2^239 < n")
}
