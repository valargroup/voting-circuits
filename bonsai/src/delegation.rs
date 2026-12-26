//! The address list, the governance nullifier and the VAN, outside the circuit.
//!
//! The VAN, the domain tags and the list tree come from `voting-circuits` and `imt-tree`, which
//! are on Zakura 7. Hinoki needs Zakura 8, so values cross between the two as canonical bytes.

use ff::PrimeField;
use halo2_poseidon::{ConstantLength, Hash, P128Pow5T3};
use imt_tree::build_levels;
pub use pasta_curves::pallas::Base as Fp;
use pasta_curves_7::pallas::Base as Fp7;
use voting_circuits::delegation::{bonsai_address_list_leaf, bonsai_governance_nullifier};

/// Depth of the address list tree. The vote commitment tree has the same shape at depth 24.
pub const LIST_DEPTH: usize = 28;
/// The largest balance of a list entry, in ballots: 2^30.
pub const MAX_BALANCE: u64 = 1 << 30;

fn to_v7(value: Fp) -> Fp7 {
    Option::from(Fp7::from_repr(value.to_repr())).expect("both releases have the same field")
}

fn from_v7(value: Fp7) -> Fp {
    Option::from(Fp::from_repr(value.to_repr())).expect("both releases have the same field")
}

/// Poseidon P128Pow5T3, width 3, rate 2, `ConstantLength<N>`.
pub fn poseidon<const N: usize>(inputs: [Fp; N]) -> Fp {
    Hash::<_, P128Pow5T3, ConstantLength<N>, 3, 2>::init().hash(inputs)
}

/// A 32-byte value as two field elements: bytes 0..16 and bytes 16..32, each the
/// little-endian integer of its 16 bytes.
pub fn halves(bytes: [u8; 32]) -> (Fp, Fp) {
    let half = |at: usize| {
        Fp::from_u128(u128::from_le_bytes(
            bytes[at..at + 16].try_into().expect("16 bytes"),
        ))
    };
    (half(0), half(16))
}

/// Condition 4: the leaf of a list entry, Poseidon(leaf tag, commitment low half, commitment
/// high half, balance). The balance is the address's exact total in ballots.
pub fn list_leaf(commitment: [u8; 32], balance: u64) -> Fp {
    let (low, high) = halves(commitment);
    poseidon([
        from_v7(bonsai_address_list_leaf()),
        low,
        high,
        Fp::from(balance),
    ])
}

/// The leaf of an unused position: Poseidon(0, 0), as in `vote-commitment-tree`.
pub fn empty_leaf() -> Fp {
    poseidon([Fp::zero(), Fp::zero()])
}

/// The roots of empty subtrees of heights 0 to [`LIST_DEPTH`].
fn empty_roots() -> [Fp7; LIST_DEPTH + 1] {
    let mut roots = [to_v7(empty_leaf()); LIST_DEPTH + 1];
    for height in 1..=LIST_DEPTH {
        roots[height] = imt_tree::poseidon_hash(roots[height - 1], roots[height - 1]);
    }
    roots
}

/// Where a leaf is in the list tree: its position and its siblings, lowest first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ListPath {
    pub position: u32,
    pub siblings: [Fp; LIST_DEPTH],
}

/// Why an address list was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ListError {
    ZeroBalance,
    BalanceTooLarge,
    RepeatedCommitment,
    TooManyEntries,
}

/// A tree of depth [`LIST_DEPTH`] over leaves 0, 1, 2, ... whose other leaves are empty.
/// It hashes whatever leaves it is given: [`AddressList`] is the one that checks entries.
#[derive(Clone, Debug)]
pub struct ListTree {
    root: Fp7,
    levels: Vec<Vec<Fp7>>,
    empty: [Fp7; LIST_DEPTH + 1],
}

impl ListTree {
    /// Build the tree over `leaves`, in order from position 0.
    pub fn from_leaves(leaves: Vec<Fp>) -> Self {
        assert!(leaves.len() as u64 <= 1 << LIST_DEPTH);
        let empty = empty_roots();
        let leaves = leaves.into_iter().map(to_v7).collect();
        let (root, levels) = build_levels(leaves, &empty, LIST_DEPTH);
        Self {
            root,
            levels,
            empty,
        }
    }

    /// The root of the tree.
    pub fn root(&self) -> Fp {
        from_v7(self.root)
    }

    /// The path of the leaf at `position`, which may be an empty one.
    pub fn path(&self, position: u32) -> ListPath {
        assert!(u64::from(position) < 1 << LIST_DEPTH);
        let siblings = core::array::from_fn(|height| {
            let sibling = (position as usize >> height) ^ 1;
            let node = self.levels[height].get(sibling);
            from_v7(*node.unwrap_or(&self.empty[height]))
        });
        ListPath { position, siblings }
    }
}

/// An address list: entries sorted by commitment bytes, as leaves 0, 1, 2, ... of a [`ListTree`].
#[derive(Clone, Debug)]
pub struct AddressList {
    entries: Vec<([u8; 32], u64)>,
    tree: ListTree,
}

impl AddressList {
    /// Sort the entries by commitment bytes and build the tree. An entry is a commitment and
    /// its balance in ballots, from 1 to [`MAX_BALANCE`]. A commitment appears once.
    pub fn new(mut entries: Vec<([u8; 32], u64)>) -> Result<Self, ListError> {
        if entries.len() as u64 > 1 << LIST_DEPTH {
            return Err(ListError::TooManyEntries);
        }
        entries.sort_unstable();
        if entries.windows(2).any(|pair| pair[0].0 == pair[1].0) {
            return Err(ListError::RepeatedCommitment);
        }
        if entries.iter().any(|&(_, balance)| balance == 0) {
            return Err(ListError::ZeroBalance);
        }
        if entries.iter().any(|&(_, balance)| balance > MAX_BALANCE) {
            return Err(ListError::BalanceTooLarge);
        }
        let tree = ListTree::from_leaves(
            entries
                .iter()
                .map(|&(commitment, balance)| list_leaf(commitment, balance))
                .collect(),
        );
        Ok(Self { entries, tree })
    }

    /// The entries in list order.
    pub fn entries(&self) -> &[([u8; 32], u64)] {
        &self.entries
    }

    /// The root of the address list tree.
    pub fn root(&self) -> Fp {
        self.tree.root()
    }

    /// The position of a commitment's entry.
    pub fn position(&self, commitment: &[u8; 32]) -> Option<u32> {
        self.entries
            .binary_search_by(|(entry, _)| entry.cmp(commitment))
            .ok()
            .map(|position| position as u32)
    }

    /// The path of the leaf at `position`, which may be an empty one.
    pub fn path(&self, position: u32) -> ListPath {
        self.tree.path(position)
    }
}

/// Condition 6: the governance nullifier, Poseidon(tag, nk low half, nk high half, round ID).
pub fn gov_null_hash(nk: [u8; 32], vote_round_id: Fp) -> Fp {
    let (low, high) = halves(nk);
    poseidon([
        from_v7(bonsai_governance_nullifier()),
        low,
        high,
        vote_round_id,
    ])
}

/// Condition 8: the VAN, `voting_circuits::delegation::van_commitment_hash`.
pub fn van_commitment_hash(
    g_d_x: Fp,
    pk_d_x: Fp,
    num_ballots: Fp,
    vote_round_id: Fp,
    van_comm_rand: Fp,
) -> Fp {
    from_v7(voting_circuits::delegation::van_commitment_hash(
        to_v7(g_d_x),
        to_v7(pk_d_x),
        to_v7(num_ballots),
        to_v7(vote_round_id),
        to_v7(van_comm_rand),
    ))
}
