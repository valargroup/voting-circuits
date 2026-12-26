//! Real proofs of the whole statement for made-up keys. The witness and the public values come
//! from `bonsai-vote` and from `zpq-blake2-160` 0.5.0-alpha.1, never
//! from the circuit.
//!
//! One key is compiled for all tests, and a lock keeps proofs from running at the same time.

#[allow(dead_code)]
#[path = "../../tests/support/mod.rs"]
mod support;

use std::sync::{LazyLock, Mutex};

use bonsai_vote::{
    delegation::{
        empty_leaf, gov_null_hash, list_leaf, van_commitment_hash, AddressList, ListPath, ListTree,
        MAX_BALANCE,
    },
    leaf0, root_from_leaf0, vote_nk,
};
use bonsai_vote_circuit::{
    binary_circuit, binary_inputs_from_round_bytes, bound_cells, Instance, Key, ProveError, Witness,
};
use ff::{Field, FromUniformBytes, PrimeField};
use pasta_curves::pallas::Base as Fp;
use support::{list_path_root, made_up_key, MadeUpKey, Mode};

static KEY: LazyLock<&Key> = LazyLock::new(|| Key::cached().expect("the key compiles"));
static ONE_PROOF_AT_A_TIME: Mutex<()> = Mutex::new(());

fn made_up_field(tag: u64) -> Fp {
    let mut wide = [0; 64];
    for (i, byte) in wide.iter_mut().enumerate() {
        *byte = (tag as u8).wrapping_mul(53) ^ (i as u8).wrapping_mul(19).wrapping_add(0x21);
    }
    wide[..8].copy_from_slice(&tag.to_le_bytes());
    Fp::from_uniform_bytes(&wide)
}

fn made_up_commitment(tag: u8) -> [u8; 32] {
    core::array::from_fn(|i| tag.wrapping_mul(71) ^ (i as u8).wrapping_mul(29).wrapping_add(0x44))
}

const ROUND_A: u64 = 1000;
const ROUND_B: u64 = 2000;
const CTX: u64 = 3000;

/// A made-up Bonsai key built by the real Bonsai crate, with its siblings of top leaf 0, its
/// balance on the list and a made-up voting key address.
#[derive(Clone, Debug)]
struct Voter {
    sk_seed: [u8; 20],
    public_key: [u8; 40],
    siblings: [[u8; 20]; 16],
    commitment: [u8; 32],
    balance: u64,
    g_d_x: Fp,
    pk_d_x: Fp,
    van_comm_rand: Fp,
}

impl Voter {
    fn new(tag: u8, mode: Mode, balance: u64) -> Self {
        let MadeUpKey {
            sk_seed,
            public_key,
            siblings,
            commitment,
        } = made_up_key(tag, mode);
        let salt = u64::from(tag) * 16 + mode as u64 * 8;
        Self {
            sk_seed,
            public_key,
            siblings,
            commitment,
            balance,
            g_d_x: made_up_field(salt + 1),
            pk_d_x: made_up_field(salt + 2),
            van_comm_rand: made_up_field(salt + 3),
        }
    }

    fn public_seed(&self) -> [u8; 20] {
        self.public_key[..20].try_into().unwrap()
    }

    fn nk(&self, vote_round_id: Fp) -> [u8; 32] {
        vote_nk(vote_round_id.to_repr(), self.public_key, self.sk_seed)
    }

    fn gov_null(&self, vote_round_id: Fp) -> Fp {
        gov_null_hash(self.nk(vote_round_id), vote_round_id)
    }

    fn van_comm(&self, vote_round_id: Fp) -> Fp {
        self.van_comm_for(Fp::from(self.balance), vote_round_id)
    }

    fn van_comm_for(&self, ballots: Fp, vote_round_id: Fp) -> Fp {
        van_commitment_hash(
            self.g_d_x,
            self.pk_d_x,
            ballots,
            vote_round_id,
            self.van_comm_rand,
        )
    }

    fn witness(&self, path: ListPath) -> Witness {
        Witness {
            sk_seed: self.sk_seed,
            public_seed: self.public_seed(),
            siblings: self.siblings,
            balance: self.balance,
            list_position: path.position,
            list_siblings: path.siblings,
            g_d_x: self.g_d_x,
            pk_d_x: self.pk_d_x,
            van_comm_rand: self.van_comm_rand,
        }
    }
}

/// Four voters and an address list of 14 entries that holds them among ten made-up addresses.
struct World {
    voters: [Voter; 4],
    list: AddressList,
}

static WORLD: LazyLock<World> = LazyLock::new(|| {
    let voters = [
        Voter::new(1, Mode::Regular, 5),
        Voter::new(2, Mode::Regular, MAX_BALANCE),
        Voter::new(1, Mode::Custody, 64),
        Voter::new(2, Mode::Custody, 849),
    ];
    let mut entries: Vec<_> = voters
        .iter()
        .map(|voter| (voter.commitment, voter.balance))
        .collect();
    let balances = [1, 2, 4, 8, 16, 512, 4096, 1 << 20, 1 << 29, MAX_BALANCE];
    entries.extend(
        (0u8..)
            .zip(balances)
            .map(|(i, w)| (made_up_commitment(i), w)),
    );
    World {
        voters,
        list: AddressList::new(entries).unwrap(),
    }
});

impl World {
    fn path(&self, voter: &Voter) -> ListPath {
        let position = self.list.position(&voter.commitment).expect("on the list");
        self.list.path(position)
    }

    /// The honest instance and witness of a voter, all from `bonsai-vote`.
    fn case(&self, voter: usize, round: u64, ctx: u64) -> (Instance, Witness) {
        let voter = &self.voters[voter];
        let vote_round_id = made_up_field(round);
        let instance = Instance {
            vote_round_id,
            list_root: self.list.root(),
            gov_null: voter.gov_null(vote_round_id),
            van_comm: voter.van_comm(vote_round_id),
            ctx: made_up_field(ctx),
        };
        (instance, voter.witness(self.path(voter)))
    }

    /// An honest voter's statement and witness, but with a VAN for `ballots`.
    fn with_van_comm_for(&self, voter: usize, ballots: Fp) -> (Instance, Witness) {
        let (mut instance, witness) = self.case(voter, ROUND_A, CTX);
        instance.van_comm = self.voters[voter].van_comm_for(ballots, instance.vote_round_id);
        (instance, witness)
    }
}

fn prove(instance: &Instance, witness: &Witness) -> Result<Vec<u8>, ProveError> {
    let _one = ONE_PROOF_AT_A_TIME
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    KEY.prove(instance, witness)
}

/// Whether a prover holding `witness` gets a proof of `instance` that verifies.
fn proves(instance: &Instance, witness: &Witness) -> bool {
    match prove(instance, witness) {
        Ok(proof) => KEY.verify(instance, &proof),
        Err(error) => {
            println!("proving failed: {error}");
            false
        }
    }
}

/// Statements that differ from `instance` in one public input, or have two swapped.
fn changed(instance: &Instance) -> Vec<(&'static str, Instance)> {
    let changes: [(&str, fn(&mut Instance, Fp)); 5] = [
        ("round ID", |s, delta| s.vote_round_id += delta),
        ("list root", |s, delta| s.list_root += delta),
        ("nullifier", |s, delta| s.gov_null += delta),
        ("VAN", |s, delta| s.van_comm += delta),
        ("ctx", |s, delta| s.ctx += delta),
    ];
    let mut out = Vec::new();
    for delta in [
        Fp::ONE,
        -Fp::ONE,
        Fp::from_u128(1 << 127),
        made_up_field(77),
    ] {
        for (what, change) in changes {
            let mut wrong = *instance;
            change(&mut wrong, delta);
            out.push((what, wrong));
        }
    }
    let mut swapped = *instance;
    core::mem::swap(&mut swapped.gov_null, &mut swapped.van_comm);
    out.push(("nullifier and VAN swapped", swapped));
    out
}

/// An honest proof verifies for `bonsai-vote`'s nullifier and VAN, and is rejected for every
/// changed public input and when its bytes are changed, cut or extended.
fn honest(voter: usize) {
    let (instance, witness) = WORLD.case(voter, ROUND_A, CTX);
    let proof = prove(&instance, &witness).expect("an honest proof");
    assert!(KEY.verify(&instance, &proof), "voter {voter}");

    for (what, wrong) in changed(&instance) {
        assert_ne!(wrong, instance);
        assert!(!KEY.verify(&wrong, &proof), "changed {what}");
    }

    let mut damaged = proof.clone();
    damaged[proof.len() / 2] ^= 1;
    assert!(!KEY.verify(&instance, &damaged));
    assert!(!KEY.verify(&instance, &proof[..proof.len() - 1]));
    assert!(!KEY.verify(&instance, &[&proof[..], &[0]].concat()));
}

/// Changes when the circuit, the opening parameters or the transcript domain change. Proofs made
/// for one key do not verify under another.
#[test]
fn key_fingerprint_unchanged() {
    let actual = KEY.digest();
    let expected = [
        0xb0, 0x3b, 0x89, 0x32, 0x29, 0x6c, 0xe4, 0x1e, 0x7c, 0xea, 0xe4, 0x3e, 0x29, 0xa0, 0x4d,
        0xc1, 0x90, 0xa7, 0x58, 0x50, 0x30, 0x9f, 0x40, 0x3f, 0x35, 0xd8, 0xef, 0x20, 0xd0, 0x8e,
        0x60, 0x2a,
    ];
    assert_eq!(
        actual, expected,
        "Bonsai delegation key fingerprint changed; if intentional, update `expected` to:\n{actual:02x?}"
    );
}

#[test]
fn honest_regular_key_1_with_5_ballots() {
    assert_eq!(WORLD.voters[0].balance, 5);
    honest(0);
}

#[test]
fn honest_regular_key_2_with_the_largest_balance() {
    assert_eq!(WORLD.voters[1].balance, MAX_BALANCE);
    honest(1);
}

#[test]
fn honest_custody_key_1_with_64_ballots() {
    assert_eq!(WORLD.voters[2].balance, 64);
    honest(2);
}

#[test]
fn honest_custody_key_2_with_849_ballots() {
    assert_eq!(WORLD.voters[3].balance, 849);
    honest(3);
}

/// The VAN hashes the balance cell of the list leaf, so it holds the whole balance: not one
/// ballot more or less, not a power of two below it, and not a number near the modulus.
#[test]
fn a_van_for_anything_but_the_balance_is_rejected() {
    for (voter, wrong) in [
        (0, &[0, 1, 4, 6, 8, 1 << 30, u64::MAX][..]),
        (1, &[MAX_BALANCE - 1, MAX_BALANCE + 1, 0]),
        (3, &[848, 850, 512, 1024, 1, 0]),
    ] {
        let balance = WORLD.voters[voter].balance;
        for &ballots in wrong {
            assert_ne!(ballots, balance);
            let (instance, witness) = WORLD.with_van_comm_for(voter, Fp::from(ballots));
            assert!(!proves(&instance, &witness), "{ballots} of {balance}");
        }
        let near_modulus = [
            -Fp::ONE,
            -Fp::from(balance),
            Fp::from(balance) - Fp::from(1 << 30),
        ];
        for ballots in near_modulus {
            let (instance, witness) = WORLD.with_van_comm_for(voter, ballots);
            assert!(!proves(&instance, &witness), "{ballots:?} of {balance}");
        }
        let (instance, witness) = WORLD.with_van_comm_for(voter, Fp::from(balance));
        assert!(proves(&instance, &witness), "all {balance}");
    }
}

/// A prover who also lies about the balance in the witness, to match the VAN, no longer
/// matches the list.
#[test]
fn a_van_and_balance_that_agree_but_differ_from_the_list_are_rejected() {
    for ballots in [848, 850, 512, 1024] {
        let (instance, mut witness) = WORLD.with_van_comm_for(3, Fp::from(ballots));
        witness.balance = ballots;
        assert!(!proves(&instance, &witness), "{ballots} of 849");
    }
}

#[test]
fn a_wrong_sk_seed_is_rejected() {
    let (instance, witness) = WORLD.case(0, ROUND_A, CTX);
    for (byte, bit) in [(0, 0), (19, 7)] {
        let mut wrong = witness.clone();
        wrong.sk_seed[byte] ^= 1 << bit;
        assert!(!proves(&instance, &wrong), "byte {byte} bit {bit}");
    }
    let mut other = witness.clone();
    other.sk_seed = WORLD.voters[1].sk_seed;
    assert!(!proves(&instance, &other));
}

/// A wrong SK.seed with the nullifier it gives: the address it leads to is not on the list.
#[test]
fn a_wrong_sk_seed_with_its_own_nullifier_is_rejected() {
    let (mut instance, mut witness) = WORLD.case(0, ROUND_A, CTX);
    witness.sk_seed[7] ^= 0x10;
    let nk = vote_nk(
        instance.vote_round_id.to_repr(),
        WORLD.voters[0].public_key,
        witness.sk_seed,
    );
    instance.gov_null = gov_null_hash(nk, instance.vote_round_id);
    assert!(!proves(&instance, &witness));

    let leaf = leaf0(witness.sk_seed, witness.public_seed);
    let root = root_from_leaf0(witness.public_seed, leaf, witness.siblings);
    let public_key: [u8; 40] = [witness.public_seed, root].concat().try_into().unwrap();
    assert_ne!(public_key, WORLD.voters[0].public_key);
    let nk = vote_nk(
        instance.vote_round_id.to_repr(),
        public_key,
        witness.sk_seed,
    );
    instance.gov_null = gov_null_hash(nk, instance.vote_round_id);
    assert!(!proves(&instance, &witness));
}

#[test]
fn a_flipped_sibling_bit_is_rejected() {
    let (instance, witness) = WORLD.case(0, ROUND_A, CTX);
    for (sibling, byte, bit) in [(0, 0, 0), (15, 19, 7)] {
        let mut wrong = witness.clone();
        wrong.siblings[sibling][byte] ^= 1 << bit;
        assert!(
            !proves(&instance, &wrong),
            "sibling {sibling} byte {byte} bit {bit}"
        );
    }
}

#[test]
fn a_wrong_public_seed_is_rejected() {
    let (instance, mut witness) = WORLD.case(0, ROUND_A, CTX);
    witness.public_seed[19] ^= 0x80;
    assert!(!proves(&instance, &witness));
}

/// The same honest voter against a list that leaves the address out, with every path the
/// prover could try: an empty leaf's, and a neighbour's.
#[test]
fn an_address_not_on_the_list_is_rejected() {
    let voter = &WORLD.voters[0];
    let others: Vec<_> = WORLD
        .list
        .entries()
        .iter()
        .copied()
        .filter(|(entry, _)| *entry != voter.commitment)
        .collect();
    let without = AddressList::new(others).unwrap();
    assert_eq!(without.position(&voter.commitment), None);
    let (mut instance, _) = WORLD.case(0, ROUND_A, CTX);
    instance.list_root = without.root();
    for position in [0, 5, without.entries().len() as u32] {
        assert!(
            !proves(&instance, &voter.witness(without.path(position))),
            "path of position {position}"
        );
    }
    assert_eq!(
        list_path_root(&without.path(without.entries().len() as u32), empty_leaf()),
        without.root()
    );
}

/// The right address and path with a balance other than the list entry's: with the VAN of the
/// real balance, and with the VAN of the wrong one.
#[test]
fn a_balance_other_than_the_list_entry_is_rejected() {
    let voter = &WORLD.voters[0];
    for balance in [voter.balance + 1, voter.balance - 1, 1, 8, MAX_BALANCE] {
        for van_ballots in [voter.balance, balance] {
            let (instance, mut witness) = WORLD.with_van_comm_for(0, Fp::from(van_ballots));
            witness.balance = balance;
            assert!(
                !proves(&instance, &witness),
                "balance {balance}, VAN for {van_ballots}"
            );
        }
    }
}

/// A tree made outside the list rules, whose leaf for the voter's address has `balance`.
/// The VAN is for `van_ballots`.
fn rogue_tree_case(balance: u64, van_ballots: u64) -> (Instance, Witness) {
    let voter = &WORLD.voters[0];
    let leaves = vec![
        list_leaf(made_up_commitment(90), 3),
        list_leaf(voter.commitment, balance),
        list_leaf(made_up_commitment(91), 9),
    ];
    let tree = ListTree::from_leaves(leaves);
    let path = tree.path(1);
    assert_eq!(
        list_path_root(&path, list_leaf(voter.commitment, balance)),
        tree.root()
    );
    let (mut instance, mut witness) = WORLD.with_van_comm_for(0, Fp::from(van_ballots));
    instance.list_root = tree.root();
    witness.balance = balance;
    witness.list_position = path.position;
    witness.list_siblings = path.siblings;
    (instance, witness)
}

/// Balance 0 is refused even when a tree holds a leaf with balance 0 for the address, and so
/// is a balance above 2^30. The same tree with a balance in range is accepted.
#[test]
fn a_balance_of_zero_or_above_the_limit_is_rejected() {
    let (instance, witness) = WORLD.case(0, ROUND_A, CTX);
    let mut zero = witness.clone();
    zero.balance = 0;
    assert!(!proves(&instance, &zero), "balance 0 against the real list");

    for (balance, van_ballots) in [
        (0, 0),
        (0, 1),
        (MAX_BALANCE + 1, MAX_BALANCE + 1),
        (MAX_BALANCE + 1, MAX_BALANCE),
        (1 << 31, 1 << 31),
        (1 << 40, 1 << 40),
        (u64::MAX, u64::MAX),
    ] {
        let (instance, witness) = rogue_tree_case(balance, van_ballots);
        assert!(
            !proves(&instance, &witness),
            "balance {balance}, VAN for {van_ballots}"
        );
    }
    for balance in [1, 3, MAX_BALANCE - 1, MAX_BALANCE] {
        let (instance, witness) = rogue_tree_case(balance, balance);
        assert!(proves(&instance, &witness), "balance {balance}");
    }
}

#[test]
fn a_list_path_for_another_entry_is_rejected() {
    let (instance, witness) = WORLD.case(0, ROUND_A, CTX);
    let other = WORLD.path(&WORLD.voters[1]);
    assert_ne!(other.position, witness.list_position);

    let mut wrong = witness.clone();
    wrong.list_position = other.position;
    wrong.list_siblings = other.siblings;
    assert!(!proves(&instance, &wrong), "another entry's path");

    let mut wrong = witness.clone();
    wrong.list_position = other.position;
    assert!(!proves(&instance, &wrong), "another entry's position");

    let mut wrong = witness.clone();
    wrong.list_siblings[27] += Fp::ONE;
    assert!(!proves(&instance, &wrong), "a changed top sibling");

    let mut wrong = witness.clone();
    wrong.balance = WORLD.voters[1].balance;
    wrong.list_position = other.position;
    wrong.list_siblings = other.siblings;
    assert!(
        !proves(&instance, &wrong),
        "another entry's balance and path"
    );
}

#[test]
fn a_nullifier_for_another_round_is_rejected() {
    let voter = &WORLD.voters[0];
    let (instance, witness) = WORLD.case(0, ROUND_A, CTX);
    let round_b = made_up_field(ROUND_B);

    let mut wrong = instance;
    wrong.gov_null = voter.gov_null(round_b);
    assert_ne!(wrong.gov_null, instance.gov_null);
    assert!(
        !proves(&wrong, &witness),
        "round A with round B's nullifier"
    );

    let mut wrong = instance;
    wrong.gov_null = gov_null_hash(voter.nk(round_b), instance.vote_round_id);
    assert!(
        !proves(&wrong, &witness),
        "round B's nk in round A's nullifier"
    );

    let mut wrong = instance;
    wrong.gov_null = gov_null_hash(voter.nk(instance.vote_round_id), round_b);
    assert!(!proves(&wrong, &witness), "round A's nk under round B");

    let (mut wrong, _) = WORLD.case(0, ROUND_B, CTX);
    wrong.gov_null = instance.gov_null;
    assert!(
        !proves(&wrong, &witness),
        "round B with round A's nullifier"
    );
}

#[test]
fn wrong_voting_key_coordinates_for_the_van_are_rejected() {
    let (instance, witness) = WORLD.case(0, ROUND_A, CTX);
    let mut wrong = witness.clone();
    wrong.g_d_x += Fp::ONE;
    assert!(!proves(&instance, &wrong), "g_d_x");
    let mut wrong = witness.clone();
    wrong.pk_d_x = WORLD.voters[1].pk_d_x;
    assert!(!proves(&instance, &wrong), "pk_d_x");
    let mut wrong = witness.clone();
    core::mem::swap(&mut wrong.g_d_x, &mut wrong.pk_d_x);
    assert!(!proves(&instance, &wrong), "coordinates swapped");
    let mut wrong = witness.clone();
    wrong.van_comm_rand += Fp::ONE;
    assert!(!proves(&instance, &wrong), "van_comm_rand");

    let mut other_round = instance;
    other_round.van_comm = WORLD.voters[0].van_comm(made_up_field(ROUND_B));
    assert!(!proves(&other_round, &witness), "a VAN for round B");
}

/// One address in one round has one nullifier, whatever the message, the voting key and the
/// VAN's random value. Another round gives another nullifier.
#[test]
fn the_nullifier_is_fixed_by_the_address_and_the_round() {
    let (first, witness) = WORLD.case(0, ROUND_A, CTX);

    let mut voter = WORLD.voters[0].clone();
    voter.g_d_x = made_up_field(501);
    voter.pk_d_x = made_up_field(502);
    voter.van_comm_rand = made_up_field(503);
    let second = Instance {
        van_comm: voter.van_comm(first.vote_round_id),
        ctx: made_up_field(CTX + 1),
        ..first
    };
    let second_witness = voter.witness(WORLD.path(&voter));
    assert_ne!(second.van_comm, first.van_comm);
    assert_eq!(second.gov_null, first.gov_null);
    assert!(proves(&second, &second_witness));

    let (other_round, other_witness) = WORLD.case(0, ROUND_B, CTX);
    assert!(other_witness == witness);
    assert_ne!(other_round.gov_null, first.gov_null);
    assert!(
        proves(&other_round, &witness),
        "the same witness in round B"
    );
}

/// Round IDs that need all 255 bits prove, so the round ID cell is stored 255 bits wide. That
/// width is the condition under which Hinoki compares a bound cell with the modulus.
#[test]
fn the_largest_round_ids_are_accepted() {
    let voter = &WORLD.voters[2];
    for vote_round_id in [-Fp::ONE, Fp::from_u128(1 << 127).square(), Fp::ZERO] {
        if vote_round_id != Fp::ZERO {
            assert_eq!(vote_round_id.to_repr()[31] >> 6, 1, "bit 254 is set");
        }
        let instance = Instance {
            vote_round_id,
            list_root: WORLD.list.root(),
            gov_null: voter.gov_null(vote_round_id),
            van_comm: voter.van_comm(vote_round_id),
            ctx: made_up_field(CTX),
        };
        assert!(proves(&instance, &voter.witness(WORLD.path(voter))));
    }
}

/// 32 bytes holding `value + p` as a little-endian integer, where p is the Pallas base field
/// modulus. They decode to no field element, and name the same residue as `value`.
fn alias_bytes(value: Fp) -> [u8; 32] {
    let mut modulus = (-Fp::ONE).to_repr();
    modulus[0] += 1;
    let mut out = [0; 32];
    let mut carry = 0u16;
    for (i, byte) in out.iter_mut().enumerate() {
        let sum = u16::from(value.to_repr()[i]) + u16::from(modulus[i]) + carry;
        *byte = sum as u8;
        carry = sum >> 8;
    }
    assert_eq!(carry, 0, "the alias fits 256 bits");
    out
}

/// A prover who hashes `round ID + p` into nk would get a second nullifier for the same round.
/// The statement, the nullifier and the Halo 2 witness below are all made for that alias, so the
/// only thing wrong is the encoding of the round ID in the binary circuit.
#[test]
fn a_non_canonical_round_id_in_nk_is_rejected() {
    let (binary, _) = binary_circuit(&bound_cells().unwrap()).unwrap();
    assert_eq!(
        binary.input_count(),
        255 + 18 * 160,
        "round bit 255 is no input"
    );

    let voter = &WORLD.voters[0];
    let vote_round_id = Fp::from(5);
    let alias = alias_bytes(vote_round_id);
    assert_eq!(alias[31] >> 7, 0, "the alias fits the 255 bound bits");
    assert!(bool::from(Fp::from_repr(alias).is_none()));
    assert_ne!(alias, vote_round_id.to_repr());

    let honest_nk = voter.nk(vote_round_id);
    let alias_nk = vote_nk(alias, voter.public_key, voter.sk_seed);
    assert_ne!(alias_nk, honest_nk);

    let witness = voter.witness(WORLD.path(voter));
    let honest_instance = Instance {
        vote_round_id,
        list_root: WORLD.list.root(),
        gov_null: gov_null_hash(honest_nk, vote_round_id),
        van_comm: voter.van_comm(vote_round_id),
        ctx: made_up_field(CTX),
    };
    let alias_instance = Instance {
        gov_null: gov_null_hash(alias_nk, vote_round_id),
        ..honest_instance
    };
    assert_ne!(alias_instance.gov_null, honest_instance.gov_null);

    let attempt = |instance: &Instance, round_bytes: &[u8; 32]| {
        let _one = ONE_PROOF_AT_A_TIME
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let inputs = binary_inputs_from_round_bytes(round_bytes, &witness);
        match KEY.prove_with_binary_inputs(instance, &witness, &inputs) {
            Ok(proof) => KEY.verify(instance, &proof),
            Err(error) => {
                println!("proving failed: {error}");
                false
            }
        }
    };
    assert!(
        attempt(&honest_instance, &vote_round_id.to_repr()),
        "the canonical bytes through the same call"
    );
    assert!(
        !attempt(&alias_instance, &alias),
        "the alias and its nullifier"
    );
    assert!(
        !attempt(&honest_instance, &alias),
        "the alias and the honest nullifier"
    );

    let mut top_bit = vote_round_id.to_repr();
    top_bit[31] |= 0x80;
    assert_eq!(
        binary_inputs_from_round_bytes(&top_bit, &witness),
        binary_inputs_from_round_bytes(&vote_round_id.to_repr(), &witness),
        "bit 255 of the round bytes cannot be given to the circuit"
    );
}
