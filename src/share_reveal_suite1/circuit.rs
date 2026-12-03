//! The ZKP3' circuit (`docs/suite1.md` section 4).
//!
//! ZKP3' proves ZKP3's conditions on ZKP3's columns, except that the private
//! `share_comms[share_index]` must equal `Poseidon(blind, P.x, P.y, ct_digest)`
//! for the public `P` and `ct_digest`.

use std::vec::Vec;

use voting_crypto_deps::halo2_proofs::{
    circuit::{floor_planner, Layouter},
    plonk::{self, ConstraintSystem},
};
use voting_crypto_deps::pasta_curves::{arithmetic::CurveAffine, pallas, vesta};

use crate::{
    protocol_hash::poseidon_hash_in_circuit,
    share_reveal::RevealRows,
    suite1::{ct_digest, ct_digest_field, decode_pallas_point, P521_POINT_BYTES},
};

type Zkp3 = crate::share_reveal::Circuit;

/// Circuit size (2^K rows).
///
/// `CircuitCost::measure` reports a 936-row high-water mark, against ZKP3's
/// 976 on the same columns.
pub const K: u32 = 10;

const COMMITMENT_X_PUBLIC_OFFSET: usize = 1;
const COMMITMENT_Y_PUBLIC_OFFSET: usize = 2;
const CT_DIGEST_PUBLIC_OFFSET: usize = 3;
const ROWS: RevealRows = RevealRows {
    share_nullifier: 0,
    proposal_id: 4,
    vote_decision: 5,
    vote_comm_tree_root: 6,
    voting_round_id: 7,
};

/// The ZKP3' circuit, with exactly ZKP3's private witnesses.
#[derive(Clone, Debug, Default)]
pub struct Circuit {
    pub(super) base: Zkp3,
}

impl plonk::Circuit<pallas::Base> for Circuit {
    type Config = <Zkp3 as plonk::Circuit<pallas::Base>>::Config;
    type FloorPlanner = floor_planner::V1;

    fn without_witnesses(&self) -> Self {
        Self::default()
    }

    /// Reuses ZKP3's columns and gates.
    fn configure(meta: &mut ConstraintSystem<pallas::Base>) -> Self::Config {
        <Zkp3 as plonk::Circuit<pallas::Base>>::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        layouter: impl Layouter<pallas::Base>,
    ) -> Result<(), plonk::Error> {
        self.base
            .synthesize_with(&config, layouter, &ROWS, |layouter, primary_blind| {
                let mut public = Vec::with_capacity(3);
                for (name, row) in [
                    ("P.x", COMMITMENT_X_PUBLIC_OFFSET),
                    ("P.y", COMMITMENT_Y_PUBLIC_OFFSET),
                    ("ct_digest", CT_DIGEST_PUBLIC_OFFSET),
                ] {
                    public.push(layouter.assign_region(
                        || format!("copy {name} from instance"),
                        |mut region| {
                            region.assign_advice_from_instance(
                                || name,
                                config.primary,
                                row,
                                config.advices[0],
                                0,
                            )
                        },
                    )?);
                }
                let [p_x, p_y, ct_digest]: [_; 3] = public.try_into().expect("three inputs");
                poseidon_hash_in_circuit(
                    config.poseidon_chip(),
                    layouter.namespace(|| "cond4: Poseidon(blind, P.x, P.y, ct_digest)"),
                    "share_comm",
                    [primary_blind, p_x, p_y, ct_digest],
                )
            })
    }
}

/// Public inputs to ZKP3' (8 field elements), in instance-column order.
///
/// FFI callers pass them in exactly this order: `share_nullifier`, `P.x`,
/// `P.y`, `ct_digest`, `proposal_id`, `vote_decision`, `vote_comm_tree_root`,
/// `voting_round_id`. The verifier must take `proposal_id`, `vote_decision`,
/// `vote_comm_tree_root` and `voting_round_id` from authenticated chain state,
/// as for [`crate::share_reveal::Instance`], and build `P` and `ct_digest`
/// with [`Instance::from_reveal`] from the same bytes it gives the bridge
/// verifier.
#[derive(Clone, Debug)]
pub struct Instance {
    pub share_nullifier: pallas::Base,
    /// Coordinates of the revealed share commitment `P`.
    pub commitment_x: pallas::Base,
    pub commitment_y: pallas::Base,
    /// `ct_digest` of the revealed ciphertext, as a field element.
    pub ct_digest: pallas::Base,
    pub proposal_id: pallas::Base,
    pub vote_decision: pallas::Base,
    pub vote_comm_tree_root: pallas::Base,
    pub voting_round_id: pallas::Base,
}

impl Instance {
    /// Number of public inputs serialized by [`Self::to_halo2_instance`].
    pub const NUM_PUBLIC_INPUTS: usize = 8;

    /// Builds the instance from the revealed bytes: `P` is decoded with the
    /// bridge's strict rules and `ct_digest` is computed from `(A, B)`.
    /// Returns `None` if `commitment` is not a canonical non-identity point.
    pub fn from_reveal(
        share_nullifier: pallas::Base,
        commitment: &[u8],
        a: &[u8; P521_POINT_BYTES],
        b: &[u8; P521_POINT_BYTES],
        proposal_id: pallas::Base,
        vote_decision: pallas::Base,
        vote_comm_tree_root: pallas::Base,
        voting_round_id: pallas::Base,
    ) -> Option<Self> {
        let p = decode_pallas_point(commitment)?;
        let p = p
            .coordinates()
            .expect("decoded points are not the identity");
        Some(Instance {
            share_nullifier,
            commitment_x: *p.x(),
            commitment_y: *p.y(),
            ct_digest: ct_digest_field(&ct_digest(a, b)),
            proposal_id,
            vote_decision,
            vote_comm_tree_root,
            voting_round_id,
        })
    }

    /// Serializes the public inputs in instance-column order.
    pub fn to_halo2_instance(&self) -> Vec<vesta::Scalar> {
        vec![
            self.share_nullifier,
            self.commitment_x,
            self.commitment_y,
            self.ct_digest,
            self.proposal_id,
            self.vote_decision,
            self.vote_comm_tree_root,
            self.voting_round_id,
        ]
    }
}
