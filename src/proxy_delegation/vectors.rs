//! Golden vectors for ZKP #4, `test-vectors/proxy_delegation_circuit_v1.json`
//! (proxy delegation contracts v1, §13).
//!
//! `zkp4_instance` pins how [`Instance`] packs the public inputs. Its inputs
//! are edited by hand, and the test checks each case's expected outputs
//! against the code. Changing the file is a contract change.

use serde::Deserialize;
use voting_crypto_deps::pasta_curves::pallas;

use super::Instance;
use crate::{ff::PrimeField, params::VOTE_COMM_TREE_DEPTH, protocol_hash::poseidon_hash_2};

/// The committed vector file.
const COMMITTED_VECTORS: &str = include_str!("../../test-vectors/proxy_delegation_circuit_v1.json");

/// The vector file's one section; its header is prose.
#[derive(Debug, Deserialize)]
struct VectorFile {
    zkp4_instance: Vec<Case<InstanceInputs, InstanceExpected>>,
}

/// One named case.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Case<I, E> {
    name: String,
    inputs: I,
    expected: E,
}

/// The [`Instance::from_parts`] arguments, in its order.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct InstanceInputs {
    van_nullifier: String,
    r_vpk_x: String,
    r_vpk_y: String,
    vote_authority_note_new: String,
    delegation_commitment: String,
    vote_comm_tree_root: String,
    vote_comm_tree_anchor_height: String,
    voting_round_id: String,
    ea_pk_x: String,
    ea_pk_y: String,
    dc_slot_nullifier: String,
}

/// The output of [`Instance::to_halo2_instance`].
#[derive(Debug, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
struct InstanceExpected {
    public_inputs: [String; Instance::NUM_PUBLIC_INPUTS],
}

impl InstanceInputs {
    /// Constructs the instance through [`Instance::from_parts`].
    fn to_instance(&self) -> Instance {
        Instance::from_parts(
            parse_base(&self.van_nullifier),
            parse_base(&self.r_vpk_x),
            parse_base(&self.r_vpk_y),
            parse_base(&self.vote_authority_note_new),
            parse_base(&self.delegation_commitment),
            parse_base(&self.vote_comm_tree_root),
            parse_base(&self.vote_comm_tree_anchor_height),
            parse_base(&self.voting_round_id),
            parse_base(&self.ea_pk_x),
            parse_base(&self.ea_pk_y),
            parse_base(&self.dc_slot_nullifier),
        )
    }
}

/// Packs a case's instance with [`Instance::to_halo2_instance`].
fn pack(inputs: &InstanceInputs) -> InstanceExpected {
    InstanceExpected {
        public_inputs: inputs
            .to_instance()
            .to_halo2_instance()
            .into_iter()
            .map(base_hex)
            .collect::<Vec<_>>()
            .try_into()
            .expect("an instance packs NUM_PUBLIC_INPUTS field elements"),
    }
}

/// Siblings of position 0 in an otherwise empty vote commitment tree, whose
/// empty leaf is `Poseidon(0, 0)`. Shared with the circuit tests.
pub(super) fn single_leaf_path() -> [pallas::Base; VOTE_COMM_TREE_DEPTH] {
    let mut path =
        [poseidon_hash_2(pallas::Base::zero(), pallas::Base::zero()); VOTE_COMM_TREE_DEPTH];
    for level in 1..VOTE_COMM_TREE_DEPTH {
        path[level] = poseidon_hash_2(path[level - 1], path[level - 1]);
    }
    path
}

/// The canonical encoding of `value`, as hex.
fn base_hex(value: pallas::Base) -> String {
    hex::encode(value.to_repr())
}

/// Decodes lowercase hex of exactly `N` bytes.
fn parse_bytes<const N: usize>(hex: &str) -> [u8; N] {
    let bytes = hex::decode(hex).unwrap_or_else(|error| panic!("invalid hex {hex:?}: {error}"));
    assert_eq!(hex::encode(&bytes), hex, "hex must be lowercase");
    bytes
        .try_into()
        .unwrap_or_else(|bytes: Vec<u8>| panic!("expected {N} bytes, got {}", bytes.len()))
}

/// Decodes the canonical encoding of a field element.
fn parse_base(hex: &str) -> pallas::Base {
    let value: Option<pallas::Base> = pallas::Base::from_repr(parse_bytes(hex)).into();
    value.unwrap_or_else(|| panic!("{hex} is not a canonical field element"))
}

/// The committed file, parsed.
fn committed() -> VectorFile {
    serde_json::from_str(COMMITTED_VECTORS).expect("the committed vectors parse")
}

/// Every case's expected outputs are what the code computes from its inputs,
/// so the file cannot drift from the crate.
#[test]
fn committed_vectors_recompute_from_inputs() {
    let file = committed();
    assert!(!file.zkp4_instance.is_empty());
    for case in &file.zkp4_instance {
        assert_eq!(
            pack(&case.inputs),
            case.expected,
            "zkp4_instance/{}",
            case.name
        );
    }
}
