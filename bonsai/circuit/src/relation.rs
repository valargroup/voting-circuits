//! Conditions 1, 2, 3 and 5 of the Bonsai delegation proof as binary gadgets.
//!
//! The Bonsai hashes follow sections 3 and 4 of the Bonsai specification. Bits are least
//! significant first within a byte. A node is 160 wires.

use halo2_gadgets::utilities::hinoki::blake2b::binary::{self as blake2b, temporary::Prefix};
use hinoki::{BinaryCircuitBuilder as Builder, BinaryWire as Wire};
use zpq_blake2_160::params;

/// Bits in a node, in SK.seed and in the public seed.
pub const NODE_BITS: usize = 8 * params::N;
/// Height of the top tree.
pub const TOP_HEIGHT: usize = params::HEIGHTS[TOP_LAYER as usize];
const TOP_LAYER: u8 = 2;

/// Address type of a chain step.
pub const TYPE_CHAIN: u8 = 0;
/// Address type of the compression of the chain ends.
pub const TYPE_PUBLIC_KEY: u8 = 1;
/// Address type of a tree parent.
pub const TYPE_TREE: u8 = 2;
/// Address type of a one-time secret.
pub const TYPE_SECRET: u8 = 5;

/// BLAKE2b personalization of a PQ output's commitment.
pub const COMMITMENT_PERSONALIZATION: &[u8; 16] = b"ZcashIP273Script";
/// BLAKE2s personalization of the nullifier key.
pub const VOTE_NK_PERSONALIZATION: &[u8; 8] = b"ZVoteNk1";

type Res<T> = Result<T, &'static str>;

/// Constant wires for `bytes`.
fn constant_bytes(bytes: &[u8]) -> Vec<Wire> {
    blake2b::message_bits(bytes).map(Wire::constant).collect()
}

/// The 22-byte address in the top layer's only tree: layer 2, tree 0 as eight bytes, the type,
/// then three big-endian words.
pub fn top_address(kind: u8, words: [u32; 3]) -> [u8; 22] {
    let mut out = [0; 22];
    out[0] = TOP_LAYER;
    out[9] = kind;
    for (chunk, word) in out[10..].chunks_exact_mut(4).zip(words) {
        chunk.copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn check_node(wires: &[Wire]) -> Res<()> {
    if wires.len() == NODE_BITS {
        Ok(())
    } else {
        Err("expected a 20-byte node")
    }
}

/// The hashes of one key: F, H and T under its public seed.
#[derive(Debug)]
pub struct Hashes {
    seed: Vec<Wire>,
    prefix: Prefix<32>,
}

impl Hashes {
    /// Compress the padded public-seed block once for every F and H.
    pub fn new(g: &mut Builder, public_seed: &[Wire]) -> Res<Self> {
        check_node(public_seed)?;
        Ok(Self {
            seed: public_seed.to_vec(),
            prefix: Prefix::blake2s(g, public_seed)?,
        })
    }

    /// The first 20 digest bytes of the seed block followed by `suffix`. The suffix has the same
    /// length and the same constant bytes for every witness, so its zero bits stay constants.
    fn finish(&self, g: &mut Builder, suffix: &[Wire]) -> Res<Vec<Wire>> {
        self.prefix.finish(g, suffix, NODE_BITS / 8, 0, |_| true)
    }

    /// F(A, X) = first20(BLAKE2s-256(S || 44 zero bytes || A || X)).
    pub fn f(&self, g: &mut Builder, address: [u8; 22], value: &[Wire]) -> Res<Vec<Wire>> {
        check_node(value)?;
        let mut suffix = constant_bytes(&address);
        suffix.extend_from_slice(value);
        self.finish(g, &suffix)
    }

    /// H(A, L, R) = first20(BLAKE2s-256(S || 44 zero bytes || A || L || R)).
    pub fn h(
        &self,
        g: &mut Builder,
        address: [u8; 22],
        left: &[Wire],
        right: &[Wire],
    ) -> Res<Vec<Wire>> {
        check_node(left)?;
        check_node(right)?;
        let mut suffix = constant_bytes(&address);
        suffix.extend_from_slice(left);
        suffix.extend_from_slice(right);
        self.finish(g, &suffix)
    }

    /// T(A, X) = first20(BLAKE2b-512(S || 108 zero bytes || A || X)) over the 53 chain ends.
    pub fn t(&self, g: &mut Builder, address: [u8; 22], nodes: &[Vec<Wire>]) -> Res<Vec<Wire>> {
        if nodes.len() != params::WOTS_CHAINS {
            return Err("T takes the 53 chain ends");
        }
        let mut suffix = constant_bytes(&address);
        for end in nodes {
            check_node(end)?;
            suffix.extend_from_slice(end);
        }
        let mut digest = Prefix::blake2b(g, &self.seed)?.finish(g, &suffix)?;
        digest.truncate(NODE_BITS);
        Ok(digest)
    }

    /// Condition 1: the one-time public key at layer 2, tree 0, leaf 0.
    pub fn leaf0(&self, g: &mut Builder, sk_seed: &[Wire]) -> Res<Vec<Wire>> {
        const LEAF: u32 = 0;
        let mut ends = Vec::with_capacity(params::WOTS_CHAINS);
        for chain in 0..params::WOTS_CHAINS as u32 {
            let mut value = self.f(g, top_address(TYPE_SECRET, [LEAF, chain, 0]), sk_seed)?;
            for step in 0..params::WOTS_MAX_DIGIT {
                value = self.f(g, top_address(TYPE_CHAIN, [LEAF, chain, step]), &value)?;
            }
            ends.push(value);
        }
        self.t(g, top_address(TYPE_PUBLIC_KEY, [LEAF, 0, 0]), &ends)
    }

    /// Condition 2: the root from leaf 0 and its 16 siblings, lowest first. Leaf 0 is the left
    /// child at every height, and the parent at height `j` has address words (0, j, 0).
    pub fn root_from_leaf0(
        &self,
        g: &mut Builder,
        leaf: &[Wire],
        siblings: &[Vec<Wire>],
    ) -> Res<Vec<Wire>> {
        if siblings.len() != TOP_HEIGHT {
            return Err("the top tree has 16 levels");
        }
        let mut current = leaf.to_vec();
        for (height, sibling) in (1u32..).zip(siblings) {
            current = self.h(g, top_address(TYPE_TREE, [0, height, 0]), &current, sibling)?;
        }
        Ok(current)
    }
}

/// Condition 3: BLAKE2b-256 personalized `ZcashIP273Script` over `0x28 || S || root || 0xba`.
/// The 256 digest bits are not committed slots.
pub fn commitment(g: &mut Builder, public_seed: &[Wire], root: &[Wire]) -> Res<Vec<Wire>> {
    check_node(public_seed)?;
    check_node(root)?;
    let mut body = constant_bytes(&[0x28]);
    body.extend_from_slice(public_seed);
    body.extend_from_slice(root);
    body.extend(constant_bytes(&[0xba]));
    let digest = blake2b::hash_unassigned::<4>(g, COMMITMENT_PERSONALIZATION, &body)?;
    Ok(digest.into_iter().flatten().collect())
}

/// Condition 5: BLAKE2s-256 personalized `ZVoteNk1` over `vote_round_id || S || root || SK.seed`.
/// The 256 digest bits are committed slots, in order.
pub fn vote_nk(
    g: &mut Builder,
    vote_round_id: &[Wire],
    public_seed: &[Wire],
    root: &[Wire],
    sk_seed: &[Wire],
) -> Res<Vec<Wire>> {
    if vote_round_id.len() != 256 {
        return Err("a round ID is 32 bytes");
    }
    check_node(public_seed)?;
    check_node(root)?;
    check_node(sk_seed)?;
    let message = [vote_round_id, public_seed, root, sk_seed].concat();
    let digest = blake2b::hash_256s(g, VOTE_NK_PERSONALIZATION, &message)?;
    Ok(digest.into_iter().flatten().collect())
}
