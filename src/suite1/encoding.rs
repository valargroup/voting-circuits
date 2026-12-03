//! Suite 1 byte encodings (`docs/suite1.md` section 1).
//!
//! Integers are unsigned little-endian. Every hash input starts with
//! `LP(tag)`, where `LP(x) = u32le(len(x)) || x`, and uses unpersonalized
//! BLAKE2b. RustCrypto `p521` takes big-endian bytes, so P-521 scalars are
//! reversed at that boundary.

use blake2b_simd::{Params, State};
use p521::elliptic_curve::{point::DecompressPoint, sec1::ToEncodedPoint, subtle::Choice};
use voting_crypto_deps::pasta_curves::pallas;

use crate::{
    ff::{FromUniformBytes, PrimeField},
    group::GroupEncoding,
};

/// Crypto suite identifier for P-521 share encryption.
pub const SUITE_ID: u32 = 1;

/// Length of a compressed Pallas point.
pub const PALLAS_POINT_BYTES: usize = 32;

/// Length of a SEC1 compressed P-521 point.
pub const P521_POINT_BYTES: usize = 67;

const CT_DIGEST_TAG: &[u8] = b"ShieldedVote-ct-v1";
const EA_PK_DIGEST_TAG: &[u8] = b"ShieldedVote-eapk-v1";

/// Starts an unpersonalized BLAKE2b state with a `len`-byte output and `LP(tag)` absorbed.
pub(super) fn tagged_hash(len: usize, tag: &[u8]) -> State {
    let mut state = Params::new().hash_length(len).to_state();
    state.update(&(tag.len() as u32).to_le_bytes());
    state.update(tag);
    state
}

/// `ToScalar_q`: the 64-byte little-endian integer reduced modulo the Pallas scalar order.
pub(super) fn to_scalar_q(bytes: &[u8; 64]) -> pallas::Scalar {
    pallas::Scalar::from_uniform_bytes(bytes)
}

/// `ToScalar_n`: the 128-byte little-endian integer reduced modulo the P-521 order `n`.
///
/// Both 64-byte halves are below `2^512 < n`, so the reduction is
/// `lo + hi * 2^512` in the scalar field.
pub(super) fn to_scalar_n(bytes: &[u8; 128]) -> p521::Scalar {
    let lo = p521_scalar_from_le(&bytes[..64]).expect("2^512 < n");
    let hi = p521_scalar_from_le(&bytes[64..]).expect("2^512 < n");
    let mut two_512 = [0u8; 65];
    two_512[64] = 1;
    lo + hi * p521_scalar_from_le(&two_512).expect("2^512 < n")
}

/// Decodes a little-endian integer of at most 66 bytes as a P-521 scalar,
/// returning `None` unless it is below `n`.
pub(super) fn p521_scalar_from_le(bytes: &[u8]) -> Option<p521::Scalar> {
    if bytes.len() > 66 {
        return None;
    }
    let mut be = p521::FieldBytes::default();
    for (dst, src) in be.iter_mut().rev().zip(bytes) {
        *dst = *src;
    }
    p521::Scalar::from_bytes(&be).into()
}

/// Encodes a P-521 scalar as 66 bytes little-endian.
pub(super) fn p521_scalar_to_le(scalar: &p521::Scalar) -> [u8; 66] {
    let mut le = [0u8; 66];
    le.copy_from_slice(&scalar.to_bytes());
    le.reverse();
    le
}

/// Decodes a compressed Pallas point, rejecting every encoding but a
/// canonical non-identity point.
///
/// The all-zero identity encoding is checked before decoding.
pub fn decode_pallas_point(bytes: &[u8]) -> Option<pallas::Affine> {
    let bytes: [u8; PALLAS_POINT_BYTES] = bytes.try_into().ok()?;
    if bytes == [0; PALLAS_POINT_BYTES] {
        return None;
    }
    pallas::Affine::from_bytes(&bytes).into()
}

/// Decodes a 67-byte SEC1 compressed P-521 point.
///
/// Only the `0x02` and `0x03` tags are accepted, so the identity and the
/// compact (`0x05`) and uncompressed (`0x04`) forms are rejected before
/// decoding. Decompression checks that `x < p` and that the point is on the
/// curve, and never yields the identity.
pub fn decode_p521_point(bytes: &[u8]) -> Option<p521::AffinePoint> {
    if bytes.len() != P521_POINT_BYTES || !matches!(bytes[0], 0x02 | 0x03) {
        return None;
    }
    let x = p521::FieldBytes::clone_from_slice(&bytes[1..]);
    p521::AffinePoint::decompress(&x, Choice::from(bytes[0] & 1)).into()
}

/// Encodes a non-identity P-521 point as 67-byte SEC1 compressed bytes.
pub(super) fn encode_p521_point(point: &p521::AffinePoint) -> [u8; P521_POINT_BYTES] {
    point
        .to_encoded_point(true)
        .as_bytes()
        .try_into()
        .expect("non-identity P-521 points compress to 67 bytes")
}

/// Computes `ct_digest`: `BLAKE2b-256(LP("ShieldedVote-ct-v1") || A || B)`
/// with the top six bits cleared, so it reads as a 250-bit Pallas base field
/// element.
pub fn ct_digest(a: &[u8; P521_POINT_BYTES], b: &[u8; P521_POINT_BYTES]) -> [u8; 32] {
    let mut digest: [u8; 32] = tagged_hash(32, CT_DIGEST_TAG)
        .update(a)
        .update(b)
        .finalize()
        .as_bytes()
        .try_into()
        .expect("32-byte hash");
    digest[31] &= 0x03;
    digest
}

/// Reads a `ct_digest` as the Pallas base field element the circuits hash.
pub fn ct_digest_field(digest: &[u8; 32]) -> pallas::Base {
    pallas::Base::from_repr(*digest).expect("ct_digest is below 2^250 < p")
}

/// Computes the cast message's `ea_pk_digest`:
/// `BLAKE2b-256(LP("ShieldedVote-eapk-v1") || u32le(suite_id) || Y')`
/// (`docs/suite1.md` section 3).
pub fn ea_pk_digest(suite_id: u32, round_key: &[u8; P521_POINT_BYTES]) -> [u8; 32] {
    tagged_hash(32, EA_PK_DIGEST_TAG)
        .update(&suite_id.to_le_bytes())
        .update(round_key)
        .finalize()
        .as_bytes()
        .try_into()
        .expect("32-byte hash")
}
