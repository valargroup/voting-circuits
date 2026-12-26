//! The statement, its witness, and the two circuits that check it: the Halo 2 circuit and the
//! binary circuit bound to it.

use ff::{Field, PrimeField};
use halo2_gadgets::{
    poseidon::{
        primitives::{ConstantLength, P128Pow5T3},
        Hash, Pow5Chip, Pow5Config,
    },
    utilities::{
        cond_swap::{CondSwapChip, CondSwapConfig, CondSwapInstructions},
        hinoki::blake2b::binary::message_bits,
    },
};
use halo2_proofs::{
    circuit::{AssignedCell, Layouter, SimpleFloorPlanner, Value},
    plonk::{
        Advice, Circuit, Column, ConstraintSystem, Constraints, Error, Expression,
        Instance as InstanceColumn, Selector,
    },
    poly::Rotation,
};
use hinoki::{BinaryCircuit, BinaryCircuitBuilder, BinaryWire, CellAddress, CircuitLayout};
use pasta_curves::pallas::Base as Fp;
use zpq_blake2_160::params;

use crate::relation::{self, Hashes, NODE_BITS, TOP_HEIGHT};

/// A 20-byte node.
pub type Node = [u8; params::N];
type Cell = AssignedCell<Fp, Fp>;

/// Bits in each half of a 32-byte value. A half is the little-endian integer of 16 bytes,
/// bytes 0..16 first.
pub const HALF_BITS: usize = 128;
/// Bits of a canonical Pallas base field element.
pub const FIELD_BITS: usize = Fp::NUM_BITS as usize;
/// Depth of the address list tree.
pub const LIST_DEPTH: usize = 28;
/// The balance less one fits this many bits, so a balance is from 1 to 2^30.
pub const BALANCE_BITS: usize = 30;
/// Domain tag for Vote Authority Notes, from `voting_circuits::domain_tags`.
pub const DOMAIN_VAN: u64 = 0;
/// Full authority over 50 proposals, with reserved bit 0, as in ZKP 1 for Ironwood.
pub const MAX_PROPOSAL_AUTHORITY: u64 = (1 << 51) - 1;
/// The ASCII tag of an address list leaf.
pub const LIST_LEAF_TAG: &[u8] = b"bonsai address list leaf";
/// The ASCII tag of a governance nullifier.
pub const GOV_NULL_TAG: &[u8] = b"bonsai governance nullifier";

/// Rows of the public column, in order.
pub const VOTE_ROUND_ID_ROW: usize = 0;
pub const LIST_ROOT_ROW: usize = 1;
pub const GOV_NULL_ROW: usize = 2;
pub const VAN_COMM_ROW: usize = 3;
pub const CTX_ROW: usize = 4;
/// Cells of the public column.
pub const PUBLIC_CELLS: usize = 5;
/// Rows of the Halo 2 circuit: 2^11.
pub const ROW_LOG: u32 = 11;

const ROUND_REGION: &str = "round ID bound to binary slots";
const HALVES_REGION: &str = "commitment and nk halves bound to binary slots";

/// A short ASCII tag as a field element: the bytes, zero-padded to 32, as a little-endian
/// integer, as `string_domain_tag` does in `voting-circuits`.
pub fn string_tag(tag: &[u8]) -> Fp {
    assert!(tag.len() < 32 && tag.is_ascii());
    let mut bytes = [0; 32];
    bytes[..tag.len()].copy_from_slice(tag);
    Option::from(Fp::from_repr(bytes)).expect("a short ASCII tag is canonical")
}

fn halves(bytes: [u8; 32]) -> [Fp; 2] {
    [0, 16].map(|at| {
        Fp::from_u128(u128::from_le_bytes(
            bytes[at..at + 16].try_into().expect("16 bytes"),
        ))
    })
}

/// The private inputs. Not `Debug`, so that the spending key cannot reach a log.
#[derive(Clone, PartialEq, Eq)]
pub struct Witness {
    /// SK.seed.
    pub sk_seed: Node,
    /// The public seed S, the first half of the public key.
    pub public_seed: Node,
    /// The siblings of leaf 0 in the top tree, lowest first.
    pub siblings: [Node; TOP_HEIGHT],
    /// The balance of the address's list entry, in ballots, all of which the VAN holds.
    pub balance: u64,
    /// The position of the list entry.
    pub list_position: u32,
    /// The siblings of the list entry, lowest first.
    pub list_siblings: [Fp; LIST_DEPTH],
    /// The x-coordinate of the voting key address's g_d.
    pub g_d_x: Fp,
    /// The x-coordinate of the voting key address's pk_d.
    pub pk_d_x: Fp,
    /// The VAN's random value.
    pub van_comm_rand: Fp,
}

/// The public inputs, in the order of the public column.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Instance {
    /// The round ID.
    pub vote_round_id: Fp,
    /// The root of the address list tree.
    pub list_root: Fp,
    /// The governance nullifier.
    pub gov_null: Fp,
    /// The governance commitment (VAN).
    pub van_comm: Fp,
    /// The message tag.
    pub ctx: Fp,
}

impl Instance {
    /// Read the public column from 32-byte little-endian values, in the order of
    /// [`Instance::to_halo2_instance`]. `None` when a value is not in standard form.
    pub fn from_bytes(values: &[[u8; 32]; PUBLIC_CELLS]) -> Option<Self> {
        let mut cells = [Fp::ZERO; PUBLIC_CELLS];
        for (cell, bytes) in cells.iter_mut().zip(values) {
            *cell = Option::from(Fp::from_repr(*bytes))?;
        }
        let [vote_round_id, list_root, gov_null, van_comm, ctx] = cells;
        Some(Self {
            vote_round_id,
            list_root,
            gov_null,
            van_comm,
            ctx,
        })
    }

    /// The public column: [`PUBLIC_CELLS`] field elements.
    pub fn to_halo2_instance(&self) -> Vec<Fp> {
        vec![
            self.vote_round_id,
            self.list_root,
            self.gov_null,
            self.van_comm,
            self.ctx,
        ]
    }
}

/// Columns and gates of the Halo 2 side.
#[derive(Clone, Debug)]
pub struct Config {
    public: Column<InstanceColumn>,
    round: Column<Advice>,
    halves: Column<Advice>,
    free: Column<Advice>,
    small: Column<Advice>,
    balance_gate: Selector,
    poseidon: Pow5Config<Fp, 3, 2>,
    swap: CondSwapConfig,
}

impl Config {
    fn hash<const N: usize>(
        &self,
        mut layouter: impl Layouter<Fp>,
        message: [Cell; N],
    ) -> Result<Cell, Error> {
        let chip = Pow5Chip::construct(self.poseidon.clone());
        let hash = Hash::<Fp, _, P128Pow5T3, ConstantLength<N>, 3, 2>::init(
            chip,
            layouter.namespace(|| "Poseidon initialization"),
        )?;
        hash.hash(layouter.namespace(|| "Poseidon hash"), message)
    }
}

/// What the Halo 2 side takes from the prover.
#[derive(Clone)]
struct Private {
    commitment: [Fp; 2],
    nk: [Fp; 2],
    balance: Fp,
    list_position: u32,
    list_siblings: [Fp; LIST_DEPTH],
    g_d_x: Fp,
    pk_d_x: Fp,
    van_comm_rand: Fp,
}

/// The Halo 2 side: conditions 4, 6, 7, 8 and 9 over the Pallas base field.
///
/// Condition 7 is one equation: the balance less one is a 30-bit cell, so the balance is from
/// 1 to 2^30. The list leaf and the VAN hash the same balance cell.
#[derive(Clone, Default)]
pub struct Delegation {
    private: Value<Private>,
}

impl Delegation {
    /// The circuit for a witness whose binary side gave `commitment` and `nk`.
    pub fn new(witness: &Witness, commitment: [u8; 32], nk: [u8; 32]) -> Self {
        Self {
            private: Value::known(Private {
                commitment: halves(commitment),
                nk: halves(nk),
                balance: Fp::from(witness.balance),
                list_position: witness.list_position,
                list_siblings: witness.list_siblings,
                g_d_x: witness.g_d_x,
                pk_d_x: witness.pk_d_x,
                van_comm_rand: witness.van_comm_rand,
            }),
        }
    }
}

impl Circuit<Fp> for Delegation {
    type Config = Config;
    type FloorPlanner = SimpleFloorPlanner;

    fn without_witnesses(&self) -> Self {
        Self::default()
    }

    fn configure(meta: &mut ConstraintSystem<Fp>) -> Self::Config {
        let public = meta.instance_column();
        meta.enable_equality(public);
        let constants = meta.fixed_column();
        meta.enable_constant(constants);

        let round = meta.advice_column();
        meta.enable_equality(round);
        meta.require_binary_binding(round);

        let halves = meta.advice_column();
        meta.enable_equality(halves);
        meta.require_binary_binding(halves);
        meta.require_advice_width(halves, HALF_BITS);

        let free = meta.advice_column();
        meta.enable_equality(free);

        let small = meta.advice_column();
        meta.require_advice_width(small, BALANCE_BITS);

        let balance_gate = meta.selector();
        meta.create_gate("balance = balance less one + 1", |meta| {
            let q = meta.query_selector(balance_gate);
            let balance = meta.query_advice(free, Rotation::cur());
            let less_one = meta.query_advice(small, Rotation::cur());
            Constraints::with_selector(q, [balance - less_one - Expression::Constant(Fp::ONE)])
        });

        let state = core::array::from_fn(|_| meta.advice_column());
        let partial_sbox = meta.advice_column();
        let rc_a = core::array::from_fn(|_| meta.fixed_column());
        let rc_b = core::array::from_fn(|_| meta.fixed_column());
        let poseidon = Pow5Chip::configure::<P128Pow5T3>(meta, state, partial_sbox, rc_a, rc_b);

        let swap_columns: [Column<Advice>; 5] = core::array::from_fn(|_| meta.advice_column());
        // The swapped pair is copied into Poseidon. The chip enables its own input column.
        meta.enable_equality(swap_columns[2]);
        meta.enable_equality(swap_columns[3]);
        let swap = CondSwapChip::configure(meta, swap_columns);

        Config {
            public,
            round,
            halves,
            free,
            small,
            balance_gate,
            poseidon,
            swap,
        }
    }

    fn synthesize(
        &self,
        config: Self::Config,
        mut layouter: impl Layouter<Fp>,
    ) -> Result<(), Error> {
        let private = self.private.as_ref();

        let vote_round_id = layouter.assign_region(
            || ROUND_REGION,
            |mut region| {
                region.assign_advice_from_instance(
                    || "round ID",
                    config.public,
                    VOTE_ROUND_ID_ROW,
                    config.round,
                    0,
                )
            },
        )?;

        let [c_low, c_high, nk_low, nk_high] = layouter.assign_region(
            || HALVES_REGION,
            |mut region| {
                let values = [
                    private.map(|p| p.commitment[0]),
                    private.map(|p| p.commitment[1]),
                    private.map(|p| p.nk[0]),
                    private.map(|p| p.nk[1]),
                ];
                let mut cells = Vec::with_capacity(4);
                for (row, value) in values.into_iter().enumerate() {
                    cells.push(region.assign_advice(|| "half", config.halves, row, || value)?);
                }
                Ok::<[Cell; 4], Error>(cells.try_into().expect("four halves"))
            },
        )?;

        // Condition 7: balance range.
        let balance = layouter.assign_region(
            || "balance from 1 to 2^30",
            |mut region| {
                let balance = private.map(|p| p.balance);
                config.balance_gate.enable(&mut region, 0)?;
                region.assign_advice(
                    || "balance less one",
                    config.small,
                    0,
                    || balance - Value::known(Fp::ONE),
                )?;
                region.assign_advice(|| "balance", config.free, 0, || balance)
            },
        )?;

        let [leaf_tag, gov_null_tag, domain_van, authority] = layouter.assign_region(
            || "constants",
            |mut region| {
                let mut constant = |row, value| {
                    region.assign_advice_from_constant(|| "constant", config.free, row, value)
                };
                Ok([
                    constant(0, string_tag(LIST_LEAF_TAG))?,
                    constant(1, string_tag(GOV_NULL_TAG))?,
                    constant(2, Fp::from(DOMAIN_VAN))?,
                    constant(3, Fp::from(MAX_PROPOSAL_AUTHORITY))?,
                ])
            },
        )?;
        let [g_d_x, pk_d_x, van_comm_rand] = layouter.assign_region(
            || "voting key address and VAN random value",
            |mut region| {
                let mut free = |row, value: Value<Fp>| {
                    region.assign_advice(|| "private", config.free, row, || value)
                };
                Ok([
                    free(0, private.map(|p| p.g_d_x))?,
                    free(1, private.map(|p| p.pk_d_x))?,
                    free(2, private.map(|p| p.van_comm_rand))?,
                ])
            },
        )?;

        // Condition 9: message binding.
        layouter.assign_region(
            || "message tag",
            |mut region| {
                region.assign_advice_from_instance(
                    || "message tag",
                    config.public,
                    CTX_ROW,
                    config.free,
                    0,
                )
            },
        )?;

        // Condition 4: address list membership.
        let mut node = config.hash(
            layouter.namespace(|| "list leaf"),
            [leaf_tag, c_low, c_high, balance.clone()],
        )?;
        let swap = CondSwapChip::construct(config.swap.clone());
        for level in 0..LIST_DEPTH {
            let sibling = private.map(|p| p.list_siblings[level]);
            let is_right = private.map(|p| p.list_position >> level & 1 == 1);
            let (left, right) = swap.swap(
                layouter.namespace(|| "list path order"),
                (node, sibling),
                is_right,
            )?;
            node = config.hash(layouter.namespace(|| "list node"), [left, right])?;
        }
        layouter.constrain_instance(node.cell(), config.public, LIST_ROOT_ROW)?;

        // Condition 6: governance nullifier integrity.
        let gov_null = config.hash(
            layouter.namespace(|| "nullifier"),
            [gov_null_tag, nk_low, nk_high, vote_round_id.clone()],
        )?;
        layouter.constrain_instance(gov_null.cell(), config.public, GOV_NULL_ROW)?;

        // Condition 8: gov commitment integrity.
        let core = config.hash(
            layouter.namespace(|| "VAN core"),
            [domain_van, g_d_x, pk_d_x, balance, vote_round_id, authority],
        )?;
        let van_comm = config.hash(layouter.namespace(|| "VAN"), [core, van_comm_rand])?;
        layouter.constrain_instance(van_comm.cell(), config.public, VAN_COMM_ROW)
    }
}

/// The Pallas cells that the binary circuit binds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BoundCells {
    /// The round ID, bound to 255 slots.
    pub vote_round_id: CellAddress,
    /// The low and high halves of the commitment, bound to 128 slots each.
    pub commitment: [CellAddress; 2],
    /// The low and high halves of nk, bound to 128 slots each.
    pub nk: [CellAddress; 2],
}

/// Find the bound cells of [`Delegation`] by static synthesis.
pub fn bound_cells() -> Result<BoundCells, String> {
    let mut round = Vec::new();
    let mut halves = Vec::new();
    CircuitLayout::from_circuit(ROW_LOG, &Delegation::default(), |_, name, cell| {
        if name == ROUND_REGION {
            round.push(cell);
        } else if name == HALVES_REGION {
            halves.push(cell);
        }
    })
    .map_err(|error| format!("layout synthesis: {error:?}"))?;
    halves.sort_unstable_by_key(|&(_, row)| row);
    let (&[vote_round_id], &[c_low, c_high, nk_low, nk_high]) = (&round[..], &halves[..]) else {
        return Err("expected one round ID cell and four half cells".into());
    };
    Ok(BoundCells {
        vote_round_id,
        commitment: [c_low, c_high],
        nk: [nk_low, nk_high],
    })
}

/// Slot numbers of the values the binary circuit computes, for reading an evaluated witness.
#[derive(Clone, Debug)]
pub struct Slots {
    /// The 256 slots of the commitment.
    pub commitment: Vec<usize>,
    /// The 256 slots of nk.
    pub nk: Vec<usize>,
}

fn inputs(g: &mut BinaryCircuitBuilder, bits: usize) -> Result<Vec<BinaryWire>, &'static str> {
    (0..bits).map(|_| g.input()).collect()
}

/// Build the binary circuit and bind it to `cells`. Inputs are, in order: the 255 bits of the
/// round ID, SK.seed, S and the 16 siblings (160 bits each).
///
/// The round ID cell is bound to the 255 input bits, and nk hashes those bits followed by a
/// constant zero bit, so the 32 round bytes in nk are the little-endian form of the public
/// round ID with the top bit zero. Hinoki's separated layout adds a comparison with the Pallas
/// modulus to a binding of a 255-bit cell, which leaves only the canonical form.
pub fn binary_circuit(cells: &BoundCells) -> Result<(BinaryCircuit, Slots), &'static str> {
    let mut g = BinaryCircuitBuilder::new().with_constant_folding();
    let mut vote_round_id = inputs(&mut g, FIELD_BITS)?;
    g.bind(cells.vote_round_id, &vote_round_id)?;
    vote_round_id.push(BinaryWire::constant(false));
    let sk_seed = inputs(&mut g, NODE_BITS)?;
    let public_seed = inputs(&mut g, NODE_BITS)?;
    let siblings = (0..TOP_HEIGHT)
        .map(|_| inputs(&mut g, NODE_BITS))
        .collect::<Result<Vec<_>, _>>()?;

    let hashes = Hashes::new(&mut g, &public_seed)?;
    let leaf = hashes.leaf0(&mut g, &sk_seed)?;
    let root = hashes.root_from_leaf0(&mut g, &leaf, &siblings)?;
    let commitment = relation::commitment(&mut g, &public_seed, &root)?
        .into_iter()
        .map(|bit| g.assign(bit, None))
        .collect::<Result<Vec<_>, _>>()?;
    let nk = relation::vote_nk(&mut g, &vote_round_id, &public_seed, &root, &sk_seed)?;

    for (value, cells) in [(&commitment, cells.commitment), (&nk, cells.nk)] {
        for (half, cell) in value.chunks(HALF_BITS).zip(cells) {
            g.bind(cell, half)?;
        }
    }
    let slots = |wires: &[BinaryWire]| {
        wires
            .iter()
            .map(|wire| g.wire_index(wire))
            .collect::<Result<Vec<_>, _>>()
    };
    let slots = Slots {
        commitment: slots(&commitment)?,
        nk: slots(&nk)?,
    };
    Ok((g.build()?, slots))
}

/// The binary inputs for 32 round bytes and a witness, in the order of [`binary_circuit`].
/// Only the low 255 bits of the round bytes are inputs: the circuit fixes bit 255 to zero.
pub fn binary_inputs_from_round_bytes(round_bytes: &[u8; 32], witness: &Witness) -> Vec<bool> {
    message_bits(round_bytes)
        .take(FIELD_BITS)
        .chain(message_bits(&witness.sk_seed))
        .chain(message_bits(&witness.public_seed))
        .chain(witness.siblings.iter().flat_map(|node| message_bits(node)))
        .collect()
}

/// The binary inputs for a round ID and a witness, in the order of [`binary_circuit`].
pub fn binary_inputs(vote_round_id: Fp, witness: &Witness) -> Vec<bool> {
    binary_inputs_from_round_bytes(&vote_round_id.to_repr(), witness)
}

/// Read 32 bytes from an evaluated witness.
pub fn read_bytes(witness: &[bool], slots: &[usize]) -> [u8; 32] {
    assert_eq!(slots.len(), 256);
    core::array::from_fn(|byte| {
        (0..8).fold(0, |acc, bit| {
            acc | (u8::from(witness[slots[8 * byte + bit]]) << bit)
        })
    })
}
