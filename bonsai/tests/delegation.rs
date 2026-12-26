//! The list tree against `vote-commitment-tree`, the list rules and the nullifier.

#[allow(dead_code)]
mod support;

use bonsai_vote::delegation::{
    empty_leaf, gov_null_hash, halves, list_leaf, poseidon, AddressList, ListError, MAX_BALANCE,
};
use ff::{Field, PrimeField};
use pasta_curves::pallas::Base as Fp;
use pasta_curves_7::pallas::Base as Fp7;
use support::list_path_root;
use vote_commitment_tree::{
    incrementalmerkletree::{Hashable, Level},
    MerkleHashVote, TREE_DEPTH,
};

fn made_up_field(tag: u64) -> Fp {
    let mut wide = [0; 64];
    for (i, byte) in wide.iter_mut().enumerate() {
        *byte = (tag as u8).wrapping_mul(29) ^ (i as u8).wrapping_mul(67).wrapping_add(11);
    }
    wide[..8].copy_from_slice(&tag.to_le_bytes());
    <Fp as ff::FromUniformBytes<64>>::from_uniform_bytes(&wide)
}

fn made_up_bytes(tag: u8) -> [u8; 32] {
    core::array::from_fn(|i| tag.wrapping_mul(59) ^ (i as u8).wrapping_mul(37).wrapping_add(3))
}

#[test]
fn the_list_tree_pads_like_the_vote_commitment_tree() {
    let path = AddressList::new(Vec::new()).unwrap().path(0);
    for (height, sibling) in path.siblings.iter().enumerate().take(TREE_DEPTH + 1) {
        assert_eq!(
            sibling.to_repr(),
            MerkleHashVote::empty_root(Level::from(height as u8)).to_bytes(),
            "empty root at height {height}"
        );
    }
}

#[test]
fn six_input_poseidon_is_valars() {
    for tag in 0..5 {
        let inputs: [Fp; 6] = core::array::from_fn(|i| made_up_field(6 * tag + i as u64));
        let [a, b, c, d, e, f] = inputs.map(|value| Fp7::from_repr(value.to_repr()).unwrap());
        let valar = vote_commitment_tree::poseidon_hash_6(a, b, c, d, e, f);
        assert_eq!(poseidon(inputs).to_repr(), valar.to_repr());
    }
}

#[test]
fn halves_are_little_endian_sixteen_byte_integers() {
    let mut bytes = [0; 32];
    bytes[0] = 1;
    assert_eq!(halves(bytes), (Fp::ONE, Fp::ZERO));
    let mut bytes = [0; 32];
    bytes[16] = 2;
    assert_eq!(halves(bytes), (Fp::ZERO, Fp::from(2)));
    let mut bytes = [0; 32];
    bytes[15] = 0x80;
    assert_eq!(halves(bytes), (Fp::from_u128(1 << 127), Fp::ZERO));
    let (low, high) = halves([0xff; 32]);
    assert_eq!(low, Fp::from_u128(u128::MAX));
    assert_eq!(high, Fp::from_u128(u128::MAX));
}

fn made_up_list(entries: u8) -> AddressList {
    AddressList::new(
        (0..entries)
            .map(|i| (made_up_bytes(i), 1 + u64::from(i) * 7))
            .collect(),
    )
    .unwrap()
}

#[test]
fn every_entry_has_a_path_to_the_root() {
    for size in [0, 1, 2, 3, 8, 13] {
        let list = made_up_list(size);
        assert!(list.entries().windows(2).all(|pair| pair[0].0 < pair[1].0));
        for (position, &(commitment, balance)) in list.entries().iter().enumerate() {
            assert_eq!(list.position(&commitment), Some(position as u32));
            let path = list.path(position as u32);
            assert_eq!(
                list_path_root(&path, list_leaf(commitment, balance)),
                list.root()
            );
            assert_ne!(
                list_path_root(&path, list_leaf(commitment, balance + 1)),
                list.root()
            );
            let mut other = path;
            other.position ^= 1;
            assert_ne!(
                list_path_root(&other, list_leaf(commitment, balance)),
                list.root()
            );
        }
        let unused = list.path(u32::from(size));
        assert_eq!(list_path_root(&unused, empty_leaf()), list.root());
        assert_eq!(list.position(&made_up_bytes(200)), None);
    }
}

#[test]
fn the_root_does_not_depend_on_the_order_given() {
    let list = made_up_list(9);
    let mut reversed = list.entries().to_vec();
    reversed.reverse();
    assert_eq!(AddressList::new(reversed).unwrap().root(), list.root());
    assert_ne!(made_up_list(8).root(), list.root());
}

#[test]
fn bad_lists_are_refused() {
    let entry = made_up_bytes(1);
    assert_eq!(
        AddressList::new(vec![(entry, 0)]).unwrap_err(),
        ListError::ZeroBalance
    );
    assert_eq!(
        AddressList::new(vec![(entry, MAX_BALANCE + 1)]).unwrap_err(),
        ListError::BalanceTooLarge
    );
    assert!(AddressList::new(vec![(entry, MAX_BALANCE)]).is_ok());
    assert_eq!(
        AddressList::new(vec![(entry, 1), (entry, 2)]).unwrap_err(),
        ListError::RepeatedCommitment
    );
}

#[test]
fn the_nullifier_depends_on_nk_and_on_the_round() {
    let (nk, round) = (made_up_bytes(9), made_up_field(1));
    assert_ne!(
        gov_null_hash(nk, round),
        gov_null_hash(nk, made_up_field(2))
    );
    for byte in [0, 15, 16, 31] {
        let mut other = nk;
        other[byte] ^= 1;
        assert_ne!(gov_null_hash(nk, round), gov_null_hash(other, round));
    }
}
