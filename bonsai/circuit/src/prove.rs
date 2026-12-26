//! Compiles the key, and makes and checks proofs.

use std::sync::OnceLock;

use hinoki::{BinaryCircuit, HinokiKey, HinokiProof, InstanceShape, InstanceValue, OpeningProfile};

use crate::circuit::{
    binary_circuit, binary_inputs, bound_cells, read_bytes, Delegation, Instance, Slots, Witness,
    PUBLIC_CELLS, ROW_LOG,
};
use crate::prove_error::ProveError;

/// Hinoki's security and size settings, the same as the Orchard recovery proof in Zakura Common
/// (`orchard/src/circuit/halo2/recovery/proof/mod.rs`, `PROFILE`).
const OPENING_PROFILE: OpeningProfile<'static> = OpeningProfile {
    ladder: "beep-mask-pallas-compact:6-8~14-10",
    recursive_k: 3,
    query_grinding: 18,
    row_log: Some(16),
    final_log: 0,
};

/// Hashed into every proof, so that a proof made for another circuit is not accepted here.
const TRANSCRIPT_DOMAIN: &[u8] = b"zcash-shielded-vote:bonsai-delegation:v1";

static KEY: OnceLock<Result<Key, ProveError>> = OnceLock::new();

/// The compiled key of the delegation circuit.
#[derive(Debug)]
pub struct Key {
    key: HinokiKey,
    binary: BinaryCircuit,
    slots: Slots,
}

impl Key {
    /// The key, compiled once per process and then reused.
    pub fn cached() -> Result<&'static Self, ProveError> {
        KEY.get_or_init(Self::compile)
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Compile the key. This takes seconds: use [`Key::cached`] unless timing it.
    pub fn compile() -> Result<Self, ProveError> {
        let cells = bound_cells().map_err(ProveError::Keygen)?;
        let (binary, slots) =
            binary_circuit(&cells).map_err(|error| ProveError::Keygen(error.to_string()))?;
        let key = HinokiKey::from_circuit_with_separated_binary(
            ROW_LOG,
            &Delegation::default(),
            TRANSCRIPT_DOMAIN,
            InstanceShape::new([[InstanceValue::Field; PUBLIC_CELLS]]),
            binary.clone(),
            OPENING_PROFILE,
        )
        .map_err(ProveError::Keygen)?;
        Ok(Self { key, binary, slots })
    }

    /// The fingerprint of the key: the circuit, the opening profile and the transcript domain.
    pub fn digest(&self) -> [u8; 32] {
        self.key.key_digest()
    }

    /// Prove `instance` with `witness`, and return the bytes of the proof. Proving fails, or the
    /// proof does not verify, when the witness does not satisfy conditions 1 to 8 for the
    /// statement.
    pub fn prove(&self, instance: &Instance, witness: &Witness) -> Result<Vec<u8>, ProveError> {
        self.prove_with_binary_inputs(
            instance,
            witness,
            &binary_inputs(instance.vote_round_id, witness),
        )
    }

    /// Prove with binary inputs chosen by the caller, as a prover who does not follow
    /// [`binary_inputs`] would. The commitment and nk halves on the Halo 2 side are what the
    /// binary circuit gives for these inputs. For tests.
    #[doc(hidden)]
    pub fn prove_with_binary_inputs(
        &self,
        instance: &Instance,
        witness: &Witness,
        inputs: &[bool],
    ) -> Result<Vec<u8>, ProveError> {
        let bits = self
            .binary
            .evaluate(inputs)
            .map_err(|error| ProveError::Hinoki(error.to_string()))?;
        let circuit = Delegation::new(
            witness,
            read_bytes(&bits, &self.slots.commitment),
            read_bytes(&bits, &self.slots.nk),
        );
        drop(bits);
        self.key
            .prove_circuit_with_binary(&circuit, &[&instance.to_halo2_instance()], inputs)
            .map(|proof| proof.to_bytes())
            .map_err(ProveError::Hinoki)
    }

    /// Verify the bytes of a proof of `instance`.
    pub fn verify(&self, instance: &Instance, proof: &[u8]) -> bool {
        HinokiProof::from_bytes(&self.key, proof)
            .is_some_and(|proof| self.key.verify(&[&instance.to_halo2_instance()], &proof))
    }
}
