//! Hinoki circuit for the 9 conditions of the Bonsai delegation proof.
//!
//! The binary circuit holds the Bonsai hashes: the leaf, the root, the address commitment and
//! the nullifier key nk (conditions 1, 2, 3 and 5). The Halo 2 circuit over the Pallas base
//! field holds the Poseidon hashes: the address list leaf and its path, the nullifier and the
//! VAN (conditions 4, 6, 7 and 8), and carries the message tag (condition 9). Five Pallas cells
//! are bound to binary slots: the round ID to the 255 bits that nk hashes, and the two halves each
//! of the commitment and of nk. The commitment and nk are private.
//!
//! Condition 7 is one cell: the balance in the list leaf is also the ballots of the VAN, so a
//! VAN always holds the address's exact balance.
//!
//! Hinoki is experimental and its soundness and zero-knowledge analysis is incomplete. This
//! crate shows that the circuit accepts the values of the plain Rust, rejects the
//! wrong ones that its tests try, and what it costs. It makes no security claim.

#![deny(unsafe_code)]

mod circuit;
mod prove;
mod prove_error;

pub use circuit::{Instance, Node, Witness, LIST_DEPTH, PUBLIC_CELLS};
pub use prove::Key;
pub use prove_error::ProveError;

// Parts of the circuit that the tests check on their own.
#[doc(hidden)]
pub mod relation;
#[doc(hidden)]
pub use circuit::{
    binary_circuit, binary_inputs, binary_inputs_from_round_bytes, bound_cells, read_bytes,
    BoundCells, Slots,
};
