//! From a Bonsai (ZPQ-B2SB-160) spending key to its address and its nullifier key.
//!
//! The delegation circuit proves these steps, and wallets run them to make its witness. They
//! follow sections 3 and 4 of the Bonsai specification, `docs/spec.md`, and `tests/` compares
//! them with the `zpq-blake2-160` crate, which does not export them.
//!
//! Some functions take SK.seed, and none of them wipes the values it computes from it.

#![deny(missing_debug_implementations)]
#![deny(unsafe_code)]

pub mod delegation;

use voting_circuits::delegation::BONSAI_NK_PERSONALIZATION;
use zcash_transparent::pq::{single_key, ParameterSet};
use zpq_blake2_160::params;
pub use zpq_blake2_160::params::{N, WOTS_CHAINS};

/// A 20-byte tree node.
pub type Node = [u8; N];
/// Steps in a full chain of a one-time key.
pub const WOTS_STEPS: u32 = params::WOTS_MAX_DIGIT;
/// The top layer of the hypertree, which is layer 2.
pub const TOP_LAYER: u8 = 2;
/// Height of the top tree.
pub const TOP_HEIGHT: usize = params::HEIGHTS[TOP_LAYER as usize];

/// Address types of spec section 3.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    WotsChain = 0,
    WotsPublicKey = 1,
    Tree = 2,
    WotsSecret = 5,
}

/// The 22-byte address in the top layer's only tree: layer, tree as eight bytes, type, then
/// three big-endian words.
pub fn top_address(kind: Kind, words: [u32; 3]) -> [u8; 22] {
    let mut out = [0; 22];
    out[0] = TOP_LAYER;
    out[9] = kind as u8;
    out[10..14].copy_from_slice(&words[0].to_be_bytes());
    out[14..18].copy_from_slice(&words[1].to_be_bytes());
    out[18..22].copy_from_slice(&words[2].to_be_bytes());
    out
}

fn first20(digest: &[u8]) -> Node {
    digest[..N].try_into().expect("a digest holds a node")
}

fn blake2s_256(input: &[u8]) -> Node {
    first20(
        blake2s_simd::Params::new()
            .hash_length(32)
            .hash(input)
            .as_bytes(),
    )
}

/// F(A, X) = first20(BLAKE2s-256(S || 44 zero bytes || A || X)), 106 bytes of input.
pub fn f(public_seed: &Node, address: [u8; 22], value: &Node) -> Node {
    let mut input = [0; 64 + 22 + N];
    input[..N].copy_from_slice(public_seed);
    input[64..86].copy_from_slice(&address);
    input[86..].copy_from_slice(value);
    blake2s_256(&input)
}

/// H(A, L, R) = first20(BLAKE2s-256(S || 44 zero bytes || A || L || R)), 126 bytes of input.
pub fn h(public_seed: &Node, address: [u8; 22], left: &Node, right: &Node) -> Node {
    let mut input = [0; 64 + 22 + 2 * N];
    input[..N].copy_from_slice(public_seed);
    input[64..86].copy_from_slice(&address);
    input[86..106].copy_from_slice(left);
    input[106..].copy_from_slice(right);
    blake2s_256(&input)
}

/// T(A, X) = first20(BLAKE2b-512(S || 108 zero bytes || A || X)) over the 53 chain ends,
/// 1,210 bytes of input.
pub fn t(public_seed: &Node, address: [u8; 22], nodes: &[Node; WOTS_CHAINS]) -> Node {
    let mut input = [0; 128 + 22 + WOTS_CHAINS * N];
    input[..N].copy_from_slice(public_seed);
    input[128..150].copy_from_slice(&address);
    for (chunk, node) in input[150..].chunks_exact_mut(N).zip(nodes) {
        chunk.copy_from_slice(node);
    }
    first20(
        blake2b_simd::Params::new()
            .hash_length(64)
            .hash(&input)
            .as_bytes(),
    )
}

/// The one-time public key at layer 2, tree 0, leaf 0: each of the 53 one-time secrets
/// F(A5, SK.seed) advanced through its 7 chain steps, then the chain ends compressed with T.
pub fn leaf0(sk_seed: Node, public_seed: Node) -> Node {
    const LEAF: u32 = 0;
    let mut ends = [[0; N]; WOTS_CHAINS];
    for (chain, end) in (0u32..).zip(ends.iter_mut()) {
        let mut value = f(
            &public_seed,
            top_address(Kind::WotsSecret, [LEAF, chain, 0]),
            &sk_seed,
        );
        for step in 0..WOTS_STEPS {
            value = f(
                &public_seed,
                top_address(Kind::WotsChain, [LEAF, chain, step]),
                &value,
            );
        }
        *end = value;
    }
    t(
        &public_seed,
        top_address(Kind::WotsPublicKey, [LEAF, 0, 0]),
        &ends,
    )
}

/// PK.root from leaf 0 of the top tree and its 16 siblings, lowest first. Leaf 0 is the left
/// child at every height, and the parent at height `j` has address words (0, j, 0).
pub fn root_from_leaf0(public_seed: Node, leaf: Node, siblings: [Node; TOP_HEIGHT]) -> Node {
    let mut node = leaf;
    for (height, sibling) in (1u32..).zip(&siblings) {
        node = h(
            &public_seed,
            top_address(Kind::Tree, [0, height, 0]),
            &node,
            sibling,
        );
    }
    node
}

/// The commitment that a Bonsai address encodes, for a single signer holding `public_key`.
pub fn commitment(public_key: [u8; 40]) -> [u8; 32] {
    single_key::commitment(ParameterSet::Bonsai, &public_key)
        .expect("a Bonsai public key is 40 bytes")
}

/// The nullifier key of condition 5: BLAKE2s-256 personalized `ZVoteNk1` over
/// `vote_round_id || S || root || SK.seed`, 92 bytes. `public_key` is `S || root`.
pub fn vote_nk(vote_round_id: [u8; 32], public_key: [u8; 40], sk_seed: Node) -> [u8; 32] {
    let mut input = [0; 32 + 40 + N];
    input[..32].copy_from_slice(&vote_round_id);
    input[32..72].copy_from_slice(&public_key);
    input[72..].copy_from_slice(&sk_seed);
    *blake2s_simd::Params::new()
        .hash_length(32)
        .personal(BONSAI_NK_PERSONALIZATION)
        .hash(&input)
        .as_array()
}
