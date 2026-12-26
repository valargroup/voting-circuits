//! The VAN of a Bonsai delegation proof, spent unchanged in the vote proof (ZKP 2).
//!
//! `voting-circuits` and `vote-commitment-tree` are used as they are. They are built on another
//! release of the field crate than the Bonsai circuit, so every value crosses as its canonical
//! 32 bytes. All keys here are made up.

#[allow(dead_code)]
#[path = "../../tests/support/mod.rs"]
mod support;

use bonsai_vote::{
    delegation::{gov_null_hash, van_commitment_hash, AddressList, MAX_BALANCE},
    vote_nk,
};
use bonsai_vote_circuit::{Instance as BonsaiInstance, Key, Witness};
use ff::PrimeField;
use pasta_curves::pallas::Base as Fp;
use support::{made_up_key, Mode};
use valar_pasta::{arithmetic::CurveAffine, pallas};
use vote_commitment_tree::MemoryTreeServer;
use voting_circuits::{
    group::Curve,
    spend_auth_g_affine,
    vote_proof::{build_vote_proof_from_delegation, verify_vote_proof},
    MAX_PROPOSAL_AUTHORITY,
};
use voting_crypto_deps::orchard::keys::{FullViewingKey, Scope, SpendingKey};

type ValarFp = pallas::Base;

/// Zatoshi per ballot in the vote proof builder, which takes zatoshi. Private to
/// `voting-circuits`, where it is `BALLOT_DIVISOR`.
const ZATOSHI_PER_BALLOT: u64 = 12_500_000;
const VOTE_ROUND_ID: u64 = 1000;
const VAN_COMM_RAND: u64 = 1001;
const ANCHOR_HEIGHT: u32 = 10;

fn to_valar(value: Fp) -> ValarFp {
    ValarFp::from_repr(value.to_repr()).unwrap()
}

fn from_valar(value: ValarFp) -> Fp {
    Fp::from_repr(value.to_repr()).unwrap()
}

fn x_of(point: pallas::Affine) -> ValarFp {
    *point.coordinates().unwrap().x()
}

fn hotkey(tag: u8) -> SpendingKey {
    SpendingKey::from_bytes([tag; 32]).unwrap()
}

/// Delegate `balance` ballots from a made-up Bonsai key to `hotkey`, and return the VAN of the
/// verified proof.
fn delegate(mode: Mode, balance: u64, hotkey: &SpendingKey) -> ValarFp {
    let key = made_up_key(3, mode);
    let list = AddressList::new(vec![([7; 32], 1), (key.commitment, balance), ([9; 32], 2)]);
    let list = list.unwrap();
    let path = list.path(list.position(&key.commitment).unwrap());

    let address = FullViewingKey::from(hotkey).address_at(0u32, Scope::External);
    let g_d = voting_crypto_deps::diversified_base(&address);
    let pk_d =
        voting_crypto_deps::transmission_point(&voting_crypto_deps::transmission_key(&address));
    let [g_d_x, pk_d_x] = [g_d, pk_d].map(|point| from_valar(x_of(point.to_affine())));
    let [vote_round_id, van_comm_rand] = [VOTE_ROUND_ID, VAN_COMM_RAND].map(Fp::from);

    let witness = Witness {
        sk_seed: key.sk_seed,
        public_seed: key.public_key[..20].try_into().unwrap(),
        siblings: key.siblings,
        balance,
        list_position: path.position,
        list_siblings: path.siblings,
        g_d_x,
        pk_d_x,
        van_comm_rand,
    };
    let nk = vote_nk(vote_round_id.to_repr(), key.public_key, key.sk_seed);
    let instance = BonsaiInstance {
        vote_round_id,
        list_root: list.root(),
        gov_null: gov_null_hash(nk, vote_round_id),
        van_comm: van_commitment_hash(
            g_d_x,
            pk_d_x,
            Fp::from(balance),
            vote_round_id,
            van_comm_rand,
        ),
        ctx: Fp::from(3000),
    };
    let key = Key::cached().unwrap();
    let proof = key.prove(&instance, &witness).unwrap();
    assert!(key.verify(&instance, &proof));
    to_valar(instance.van_comm)
}

/// Whether `hotkey` can vote with `ballots` from `van_comm`, once the VAN is in the vote tree.
/// The verifier takes the root from the tree, not from the prover.
fn votes(van_comm: ValarFp, hotkey: &SpendingKey, ballots: u64, single_share: bool) -> bool {
    let mut tree = MemoryTreeServer::empty();
    tree.append(ValarFp::from(8)).unwrap();
    let position = tree.append(van_comm).unwrap();
    tree.append(ValarFp::from(9)).unwrap();
    tree.checkpoint(ANCHOR_HEIGHT).unwrap();
    let path = tree.path(position, ANCHOR_HEIGHT).unwrap();

    let bundle = build_vote_proof_from_delegation(
        hotkey,
        0,
        ballots * ZATOSHI_PER_BALLOT,
        ValarFp::from(VAN_COMM_RAND),
        ValarFp::from(VOTE_ROUND_ID),
        (*path.auth_path()).map(|sibling| sibling.inner()),
        position as u32,
        ANCHOR_HEIGHT,
        3,
        1,
        (spend_auth_g_affine() * pallas::Scalar::from(11)).to_affine(),
        pallas::Scalar::from(12),
        MAX_PROPOSAL_AUTHORITY,
        single_share,
    )
    .unwrap();
    let mut instance = bundle.instance;
    instance.vote_comm_tree_root = tree.root_at_height(ANCHOR_HEIGHT).unwrap();
    verify_vote_proof(&bundle.proof, &instance).is_ok()
}

#[test]
fn a_bonsai_van_votes_with_its_whole_balance_and_no_other() {
    let voter = hotkey(0x51);
    let van_comm = delegate(Mode::Regular, 849, &voter);
    assert!(votes(van_comm, &voter, 849, false));
    for ballots in [848, 850] {
        assert!(!votes(van_comm, &voter, ballots, false), "{ballots} of 849");
    }
    assert!(
        !votes(van_comm, &hotkey(0x52), 849, false),
        "another hotkey"
    );
}

#[test]
fn a_custody_key_votes_with_one_share() {
    let voter = hotkey(0x62);
    let van_comm = delegate(Mode::Custody, 33, &voter);
    assert!(votes(van_comm, &voter, 33, true));
}

#[test]
fn the_largest_balance_votes() {
    let voter = hotkey(0x73);
    let van_comm = delegate(Mode::Regular, MAX_BALANCE, &voter);
    assert!(votes(van_comm, &voter, MAX_BALANCE, false));
}
