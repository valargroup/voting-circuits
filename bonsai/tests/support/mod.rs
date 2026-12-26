//! Test support: made-up keys built by the real Bonsai crate, and the list path fold.

pub use bonsai_050::KeyMode as Mode;
use bonsai_vote::{
    commitment,
    delegation::{poseidon, Fp, ListPath},
    h, leaf0, root_from_leaf0, top_address, Kind, Node, N, TOP_HEIGHT,
};

/// BLAKE2b-512 of the parameter block that `docs/spec.md` of the Bonsai repository publishes.
const PARAMETER_HASH: &str = "\
    edf0bd5e5b93b2839f6da2094599800ae7c964a6c3e366dc357a8a1d2bce8907\
    b64afd357038e3baad5daeba66cb9a457399ce166d23bcb9a26c48f7df1a3e8a";

/// A made-up 40-byte secret K and 20-byte public seed S, different for each `tag`.
pub fn made_up_secrets(tag: u8) -> ([u8; 40], Node) {
    let secret = core::array::from_fn(|i| {
        tag.wrapping_mul(31)
            .wrapping_add((i as u8).wrapping_mul(7))
            .wrapping_add(3)
    });
    let public_seed = core::array::from_fn(|i| {
        tag.wrapping_mul(17) ^ (i as u8).wrapping_mul(13).wrapping_add(0x5a)
    });
    (secret, public_seed)
}

/// A made-up key, with what the delegation circuit needs of it.
pub struct MadeUpKey {
    pub sk_seed: Node,
    pub public_key: [u8; 2 * N],
    pub siblings: [Node; TOP_HEIGHT],
    pub commitment: [u8; 32],
}

/// The key of `tag` and `mode`. Its leaf 0 and public key are checked against the real crate's,
/// which shows that SK.seed and the siblings are the real ones too.
pub fn made_up_key(tag: u8, mode: Mode) -> MadeUpKey {
    let (secret, public_seed) = made_up_secrets(tag);
    let [sk_seed, sk_prf] = [0, 1].map(|role| derived_seed(&secret, mode, role));
    let real = bonsai_050::SigningKey::from_seed(mode, &mut secret.clone(), public_seed);
    let public_key = real.public_key();
    let siblings = siblings_of_leaf0(&public_seed, &sk_prf, real.top_leaves());
    let leaf = leaf0(sk_seed, public_seed);
    assert_eq!(leaf, real.top_leaves()[0]);
    let root = root_from_leaf0(public_seed, leaf, siblings);
    assert_eq!([public_seed, root].concat(), public_key);
    MadeUpKey {
        sk_seed,
        public_key,
        siblings,
        commitment: commitment(public_key),
    }
}

fn first20(hash: blake2b_simd::Hash) -> Node {
    hash.as_bytes()[..N].try_into().unwrap()
}

/// SK.seed (role 0) or SK.prf (role 1), which the real crate keeps to itself: BLAKE2b-512 keyed
/// by K over the mode byte, the role byte and the parameter hash.
fn derived_seed(secret: &[u8; 40], mode: Mode, role: u8) -> Node {
    let mode = u8::from(mode == Mode::Custody);
    let message = [&[mode, role], &hex::decode(PARAMETER_HASH).unwrap()[..]].concat();
    first20(blake2b_simd::Params::new().key(secret).hash(&message))
}

/// The 16 siblings of leaf 0 in the top tree, lowest first, from the leaves the key built. A
/// custody key built all 65,536. A regular key built 512, and derives its siblings above them
/// from SK.prf.
fn siblings_of_leaf0(public_seed: &Node, sk_prf: &Node, leaves: &[Node]) -> [Node; TOP_HEIGHT] {
    let mut level = leaves.to_vec();
    core::array::from_fn(|height| {
        if level.len() == 1 {
            let address = top_address(Kind::Tree, [0, height as u32, 1]);
            return first20(
                blake2b_simd::Params::new()
                    .key(sk_prf)
                    .personal(b"ZPQPRNv1\0\0\0\0\0\0\0\0")
                    .hash(&[&public_seed[..], &address].concat()),
            );
        }
        let sibling = level[1];
        level = (0u32..)
            .zip(level.chunks_exact(2))
            .map(|(index, pair)| {
                let address = top_address(Kind::Tree, [0, height as u32 + 1, index]);
                h(public_seed, address, &pair[0], &pair[1])
            })
            .collect();
        sibling
    })
}

/// The root an address list path gives for `leaf`. Bit `i` of the position says whether the node
/// at height `i` is a right child.
pub fn list_path_root(path: &ListPath, leaf: Fp) -> Fp {
    path.siblings
        .iter()
        .enumerate()
        .fold(leaf, |node, (height, &sibling)| {
            if path.position >> height & 1 == 0 {
                poseidon([node, sibling])
            } else {
                poseidon([sibling, node])
            }
        })
}
