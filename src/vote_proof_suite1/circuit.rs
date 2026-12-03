//! The ZKP2' circuit (`docs/suite1.md` section 3).
//!
//! Conditions 1 to 9 and 12 are ZKP2's, on ZKP2's columns. Conditions 10 and
//! 11 change:
//!
//! - **Condition 11**: `P_i = [v_i]SpendAuthG + [rho_i]ValueCommitR`. The
//!   30-bit SpendAuthG gadget copy-constrains the summed and range-checked
//!   share cell into its decomposition, and its final complete addition adds
//!   the full-width `[rho_i]ValueCommitR`. `rho_i` is not forced to be nonzero
//!   or canonical; it is used nowhere else and the chain rejects an identity
//!   `P_i`.
//! - **Condition 10**: `share_comm_i = Poseidon(blind_i, P_i.x, P_i.y, ct_digest_i)`.
//!   The circuit does not check `ct_digest_i`; the bridge proof ties it to the
//!   P-521 ciphertext at reveal.
//!
//! `ea_pk` is not a public input.

use std::vec::Vec;

use voting_crypto_deps::composition::{assign_free_advice, OrchardFixedBasesFull};
use voting_crypto_deps::halo2_gadgets::ecc::{FixedPoint, ScalarFixed};
use voting_crypto_deps::halo2_proofs::{
    circuit::{floor_planner, AssignedCell, Layouter, Value},
    plonk::{self, ConstraintSystem},
};
use voting_crypto_deps::pasta_curves::{pallas, vesta};

use crate::{
    protocol_hash::{poseidon_hash, poseidon_hash_in_circuit},
    shares_hash::compute_shares_hash_from_comms_in_circuit,
    vote_proof::{ELGAMAL_TRACK_SPLIT, PRIMARY_SHARES_HASH_COUNT},
};

type Zkp2 = crate::vote_proof::Circuit;

/// Circuit size (2^K rows).
///
/// `CircuitCost::measure` reports a 1,924-row high-water mark, against ZKP2's
/// 2,015 on the same columns. The primary track (Merkle path and VAN hashes)
/// sets it, so dropping the variable-base multiplications from the El Gamal
/// tracks does not lower `K`.
pub const K: u32 = 11;

/// Computes `share_comm = Poseidon(blind, P.x, P.y, ct_digest)` with
/// `ConstantLength<4>`, the condition 10 share commitment that ZKP3' opens.
pub fn share_commitment(
    blind: pallas::Base,
    p_x: pallas::Base,
    p_y: pallas::Base,
    ct_digest: pallas::Base,
) -> pallas::Base {
    poseidon_hash([blind, p_x, p_y, ct_digest])
}

/// The ZKP2' circuit.
#[derive(Clone, Debug, Default)]
pub struct Circuit {
    /// ZKP2's witnesses, with its El Gamal fields left unknown.
    pub(super) base: Zkp2,
    /// Condition 11 commitment randomness.
    pub(super) share_rho: [Value<pallas::Scalar>; 16],
    /// Condition 10 ciphertext digests, as field elements.
    pub(super) ct_digests: [Value<pallas::Base>; 16],
}

impl plonk::Circuit<pallas::Base> for Circuit {
    type Config = <Zkp2 as plonk::Circuit<pallas::Base>>::Config;
    type FloorPlanner = floor_planner::V1;

    fn without_witnesses(&self) -> Self {
        Self::default()
    }

    /// Reuses ZKP2's columns and gates.
    fn configure(meta: &mut ConstraintSystem<pallas::Base>) -> Self::Config {
        <Zkp2 as plonk::Circuit<pallas::Base>>::configure(meta)
    }

    fn synthesize(
        &self,
        config: Self::Config,
        layouter: impl Layouter<pallas::Base>,
    ) -> Result<(), plonk::Error> {
        self.base
            .synthesize_with(&config, layouter, |layouter, shares| {
                // Condition 11, split across ZKP2's two El Gamal tracks.
                let mut commitments = Vec::with_capacity(16);
                for (i, share) in shares.iter().enumerate() {
                    let (ecc_chip, fixed_base_30) = if i < ELGAMAL_TRACK_SPLIT {
                        (
                            config.elgamal_ecc_chip(),
                            &config.spend_auth_g_fixed_base_30,
                        )
                    } else {
                        (
                            config.elgamal_ecc_chip_b(),
                            &config.spend_auth_g_fixed_base_30_b,
                        )
                    };
                    let rho = ScalarFixed::new(
                        ecc_chip.clone(),
                        layouter.namespace(|| format!("cond11 rho[{i}]")),
                        self.share_rho[i],
                    )?;
                    let (rho_h, _) =
                        FixedPoint::from_inner(ecc_chip, OrchardFixedBasesFull::ValueCommitR).mul(
                            layouter.namespace(|| format!("cond11 [rho_{i}] ValueCommitR")),
                            rho,
                        )?;
                    commitments.push(fixed_base_30.mul_add(
                        layouter.namespace(|| format!("cond11 P[{i}]")),
                        share,
                        &rho_h.inner().x(),
                        &rho_h.inner().y(),
                    )?);
                }

                // Condition 10.
                let mut share_comms = Vec::with_capacity(16);
                for (i, (p_x, p_y)) in commitments.into_iter().enumerate() {
                    let blind = assign_free_advice(
                        layouter.namespace(|| format!("cond10 blind[{i}]")),
                        config.advices[0],
                        self.base.share_blinds[i],
                    )?;
                    let ct_digest = assign_free_advice(
                        layouter.namespace(|| format!("cond10 ct_digest[{i}]")),
                        config.advices[0],
                        self.ct_digests[i],
                    )?;
                    let chip = if i < PRIMARY_SHARES_HASH_COUNT {
                        config.poseidon_chip()
                    } else {
                        config.hash_poseidon_chip()
                    };
                    share_comms.push(poseidon_hash_in_circuit(
                        chip,
                        layouter.namespace(|| format!("cond10 share_comm[{i}]")),
                        "share_comm",
                        [blind, p_x, p_y, ct_digest],
                    )?);
                }
                let share_comms: [AssignedCell<pallas::Base, pallas::Base>; 16] =
                    share_comms.try_into().expect("16 shares");
                compute_shares_hash_from_comms_in_circuit(
                    config.hash_poseidon_chip(),
                    layouter.namespace(|| "cond10 shares_hash"),
                    share_comms,
                )
            })
    }
}

/// Public inputs to ZKP2' (9 field elements): ZKP2's instance without `ea_pk`,
/// in the same order. [`crate::vote_proof::Instance`] documents which fields
/// the verifier must authenticate.
#[derive(Clone, Debug)]
pub struct Instance {
    pub van_nullifier: pallas::Base,
    pub r_vpk_x: pallas::Base,
    pub r_vpk_y: pallas::Base,
    pub vote_authority_note_new: pallas::Base,
    pub vote_commitment: pallas::Base,
    pub vote_comm_tree_root: pallas::Base,
    /// Transcript-bound but not constrained, as in ZKP2.
    pub vote_comm_tree_anchor_height: pallas::Base,
    pub proposal_id: pallas::Base,
    pub voting_round_id: pallas::Base,
}

impl Instance {
    /// Number of public inputs serialized by [`Self::to_halo2_instance`].
    pub const NUM_PUBLIC_INPUTS: usize = 9;

    /// Serializes the public inputs in instance-column order.
    pub fn to_halo2_instance(&self) -> Vec<vesta::Scalar> {
        vec![
            self.van_nullifier,
            self.r_vpk_x,
            self.r_vpk_y,
            self.vote_authority_note_new,
            self.vote_commitment,
            self.vote_comm_tree_root,
            self.vote_comm_tree_anchor_height,
            self.proposal_id,
            self.voting_round_id,
        ]
    }
}
