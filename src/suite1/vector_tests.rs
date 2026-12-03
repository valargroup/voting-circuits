//! Checks the Rust implementation against the independent oracle's vectors
//! in `test-vectors/suite1_bridge_v1.json`.

use serde_json::Value;
use voting_crypto_deps::orchard::keys::SpendingKey;
use voting_crypto_deps::pasta_curves::pallas;

use super::encoding::{encode_p521_point, p521_scalar_from_le, p521_scalar_to_le};
use super::*;
use crate::{ff::PrimeField, gadgets::elgamal::spend_auth_g_affine, group::GroupEncoding};

const VECTORS: &str = include_str!("../../test-vectors/suite1_bridge_v1.json");

fn vectors() -> Value {
    serde_json::from_str(VECTORS).expect("vector file is valid JSON")
}

fn bytes(value: &Value) -> Vec<u8> {
    hex::decode(value.as_str().expect("hex string")).expect("valid hex")
}

fn array<const N: usize>(value: &Value) -> [u8; N] {
    bytes(value).try_into().expect("fixed-length field")
}

fn int(value: &Value) -> u32 {
    value.as_u64().expect("integer").try_into().expect("u32")
}

/// The statement with fixed-size fields, if every field has its expected length.
fn typed(st: &Value) -> Option<BridgeStatement> {
    Some(BridgeStatement {
        suite_id: int(&st["suite_id"]),
        round_id: bytes(&st["round_id"]).try_into().ok()?,
        proposal_id: int(&st["proposal_id"]),
        vote_decision: int(&st["vote_decision"]),
        nullifier: bytes(&st["nullifier"]).try_into().ok()?,
        commitment: bytes(&st["commitment"]).try_into().ok()?,
        a: bytes(&st["a"]).try_into().ok()?,
        b: bytes(&st["b"]).try_into().ok()?,
        round_key: bytes(&st["round_key"]).try_into().ok()?,
    })
}

/// Formats a verification result with the oracle's names.
fn outcome(result: Result<(), BridgeError>) -> String {
    match result {
        Ok(()) => "accept".into(),
        Err(BridgeError::ProofLength) => "proof_length".into(),
        Err(BridgeError::InvalidField(field)) => format!(
            "invalid_field:{}",
            match field {
                StatementField::RoundId => "round_id",
                StatementField::Nullifier => "nullifier",
                StatementField::Commitment => "commitment",
                StatementField::A => "a",
                StatementField::B => "b",
                StatementField::RoundKey => "round_key",
            }
        ),
        Err(BridgeError::ResponseOutOfRange) => "response_out_of_range".into(),
        Err(BridgeError::IdentityCommitment) => "identity_commitment".into(),
        Err(BridgeError::ChallengeMismatch) => "challenge_mismatch".into(),
    }
}

#[test]
fn constants_match_the_oracle() {
    let constants = &vectors()["constants"];
    assert_eq!(
        bytes(&constants["g_v"]),
        spend_auth_g_affine().to_bytes().to_vec()
    );
    assert_eq!(
        bytes(&constants["h_v"]),
        value_commit_r_affine().to_bytes().to_vec()
    );
    assert_eq!(
        bytes(&constants["g_p521"]),
        encode_p521_point(&p521::AffinePoint::GENERATOR).to_vec()
    );
    assert_eq!(
        ea_pk_digest(SUITE_ID, &array(&constants["round_key"])).to_vec(),
        bytes(&constants["ea_pk_digest"])
    );
}

#[test]
fn share_derivation_matches_the_oracle() {
    for case in vectors()["share_derivation"].as_array().unwrap() {
        let (inputs, outputs) = (&case["inputs"], &case["outputs"]);
        let sk = SpendingKey::from_bytes(array(&inputs["sk"])).unwrap();
        let base = |name: &str| pallas::Base::from_repr(array(&inputs[name])).unwrap();
        let round_key_bytes = array(&inputs["round_key"]);
        assert_eq!(int(&inputs["suite_id"]), SUITE_ID);
        let share = derive_share(
            VotePrfKey {
                sk: &sk,
                round_id: base("round_id"),
                proposal_id: inputs["proposal_id"].as_u64().unwrap(),
                van_commitment: base("van_commitment"),
            },
            int(&inputs["share_index"]).try_into().unwrap(),
            int(&inputs["vote_decision"]),
            &decode_p521_point(&round_key_bytes).unwrap(),
            &round_key_bytes,
            int(&inputs["layout"]) == 1,
            int(&inputs["value"]),
        );

        let name = &case["name"];
        assert_eq!(share.attempt, int(&outputs["attempt"]), "{name}");
        assert_eq!(
            share.rho.to_repr().to_vec(),
            bytes(&outputs["rho"]),
            "{name}"
        );
        assert_eq!(
            p521_scalar_to_le(&share.r).to_vec(),
            bytes(&outputs["r"]),
            "{name}"
        );
        assert_eq!(
            share.commitment.to_vec(),
            bytes(&outputs["commitment"]),
            "{name}"
        );
        assert_eq!(share.a.to_vec(), bytes(&outputs["a"]), "{name}");
        assert_eq!(share.b.to_vec(), bytes(&outputs["b"]), "{name}");
        assert_eq!(
            share.ct_digest.to_vec(),
            bytes(&outputs["ct_digest"]),
            "{name}"
        );
    }
}

#[test]
fn bridge_matches_the_oracle() {
    for case in vectors()["bridge"].as_array().unwrap() {
        let name = &case["name"];
        let st = &case["statement"];
        let proof = bytes(&case["proof"]);
        let result = verify_bridge_bytes(
            int(&st["suite_id"]),
            &bytes(&st["round_id"]),
            int(&st["proposal_id"]),
            int(&st["vote_decision"]),
            &bytes(&st["nullifier"]),
            &bytes(&st["commitment"]),
            &bytes(&st["a"]),
            &bytes(&st["b"]),
            &bytes(&st["round_key"]),
            &proof,
        );
        let expected = case["expected"].as_str().unwrap();
        assert_eq!(outcome(result), expected, "{name}");

        // The prover rejects an invalid statement field with the verifier's error.
        if let (true, Some(statement)) = (expected.starts_with("invalid_field"), typed(st)) {
            let any = BridgeWitness {
                value: 0,
                rho: pallas::Scalar::zero(),
                r: p521::Scalar::ZERO,
            };
            let result = prove_bridge(&any, &statement).map(drop);
            assert_eq!(outcome(result), expected, "{name}");
        }

        // Honest proofs must be reproduced byte for byte.
        if let Some(witness) = case.get("witness") {
            let statement = typed(st).unwrap();
            let witness = BridgeWitness {
                value: int(&witness["value"]),
                rho: pallas::Scalar::from_repr(array(&witness["rho"])).unwrap(),
                r: p521_scalar_from_le(&bytes(&witness["r"])).unwrap(),
            };
            assert_eq!(
                prove_bridge(&witness, &statement).unwrap().to_vec(),
                proof,
                "{name}"
            );
        }
    }
}
