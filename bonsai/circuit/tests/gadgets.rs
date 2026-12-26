//! The hash gadgets alone, evaluated without a proof, against `bonsai-vote`'s F, H and T and
//! against its leaf, root, commitment and nk. A mismatch here points at one gadget.

use bonsai_vote::{self as answer, Kind};
use bonsai_vote_circuit::{
    binary_circuit, binary_inputs, bound_cells, read_bytes,
    relation::{self, Hashes},
    Node, Witness, LIST_DEPTH,
};
use ff::{Field, PrimeField};
use halo2_gadgets::utilities::hinoki::blake2b::binary::message_bits;
use hinoki::{BinaryCircuitBuilder as Builder, BinaryWire as Wire};
use pasta_curves::pallas::Base as Fp;

fn fixed(tag: u8) -> Node {
    core::array::from_fn(|i| tag.wrapping_mul(37) ^ (i as u8).wrapping_mul(29).wrapping_add(11))
}

fn bits(bytes: &[u8]) -> Vec<bool> {
    message_bits(bytes).collect()
}

fn input(g: &mut Builder, bits: usize) -> Vec<Wire> {
    (0..bits).map(|_| g.input().unwrap()).collect()
}

/// Give every wire a slot, evaluate, and read the slots back.
fn evaluate(mut g: Builder, outputs: &[Vec<Wire>], inputs: &[bool]) -> Vec<Vec<bool>> {
    let mut slot = |wire: &Wire| {
        let wire = g.assign(wire.clone(), None).unwrap();
        g.wire_index(&wire).unwrap()
    };
    let slots: Vec<Vec<usize>> = outputs
        .iter()
        .map(|wires| wires.iter().map(&mut slot).collect())
        .collect();
    let witness = g.build().unwrap().evaluate(inputs).unwrap();
    slots
        .iter()
        .map(|slots| slots.iter().map(|&slot| witness[slot]).collect())
        .collect()
}

#[test]
fn addresses_match_the_plain_rust() {
    for words in [
        [0, 0, 0],
        [0, 52, 6],
        [0, 16, 0],
        [0x0102_0304, 0x0506_0708, 0x090a_0b0c],
    ] {
        for (kind, theirs) in [
            (relation::TYPE_CHAIN, Kind::WotsChain),
            (relation::TYPE_PUBLIC_KEY, Kind::WotsPublicKey),
            (relation::TYPE_TREE, Kind::Tree),
            (relation::TYPE_SECRET, Kind::WotsSecret),
        ] {
            assert_eq!(
                relation::top_address(kind, words),
                answer::top_address(theirs, words)
            );
        }
    }
}

#[test]
fn f_matches_the_plain_rust() {
    let cases = [
        (Kind::WotsSecret, [0, 0, 0], fixed(1), fixed(2)),
        (Kind::WotsSecret, [0, 52, 0], fixed(3), fixed(4)),
        (Kind::WotsChain, [0, 0, 0], fixed(5), fixed(6)),
        (Kind::WotsChain, [0, 52, 6], [0xff; 20], [0xff; 20]),
        (Kind::WotsChain, [0, 17, 3], [0; 20], [0; 20]),
    ];
    for (kind, words, seed, value) in cases {
        let address = answer::top_address(kind, words);
        let mut g = Builder::new().with_constant_folding();
        let seed_wires = input(&mut g, 160);
        let value_wires = input(&mut g, 160);
        let hashes = Hashes::new(&mut g, &seed_wires).unwrap();
        let out = hashes.f(&mut g, address, &value_wires).unwrap();
        let got = evaluate(g, &[out], &bits(&[seed, value].concat()));
        assert_eq!(
            got[0],
            bits(&answer::f(&seed, address, &value)),
            "{address:?}"
        );
    }
}

#[test]
fn h_matches_the_plain_rust() {
    let cases = [
        (1, fixed(7), fixed(8), fixed(9)),
        (16, fixed(10), fixed(11), fixed(12)),
        (9, [0xff; 20], [0; 20], [0xff; 20]),
    ];
    for (height, seed, left, right) in cases {
        let address = answer::top_address(Kind::Tree, [0, height, 0]);
        let mut g = Builder::new().with_constant_folding();
        let seed_wires = input(&mut g, 160);
        let left_wires = input(&mut g, 160);
        let right_wires = input(&mut g, 160);
        let hashes = Hashes::new(&mut g, &seed_wires).unwrap();
        let out = hashes
            .h(&mut g, address, &left_wires, &right_wires)
            .unwrap();
        let got = evaluate(g, &[out], &bits(&[seed, left, right].concat()));
        assert_eq!(
            got[0],
            bits(&answer::h(&seed, address, &left, &right)),
            "height {height}"
        );
    }
}

#[test]
fn t_matches_the_plain_rust() {
    for tag in [20u8, 90] {
        let seed = fixed(tag);
        let nodes: [Node; 53] = core::array::from_fn(|i| fixed(tag.wrapping_add(1 + i as u8)));
        let address = answer::top_address(Kind::WotsPublicKey, [0, 0, 0]);
        let mut g = Builder::new().with_constant_folding();
        let seed_wires = input(&mut g, 160);
        let node_wires: Vec<_> = (0..53).map(|_| input(&mut g, 160)).collect();
        let hashes = Hashes::new(&mut g, &seed_wires).unwrap();
        let out = hashes.t(&mut g, address, &node_wires).unwrap();
        let mut inputs = bits(&seed);
        inputs.extend(bits(&nodes.concat()));
        let got = evaluate(g, &[out], &inputs);
        assert_eq!(got[0], bits(&answer::t(&seed, address, &nodes)));
    }
}

#[test]
fn leaf_and_root_match_the_plain_rust() {
    let (sk_seed, seed) = (fixed(30), fixed(31));
    let siblings: [Node; 16] = core::array::from_fn(|i| fixed(40 + i as u8));
    let mut g = Builder::new().with_constant_folding();
    let sk_wires = input(&mut g, 160);
    let seed_wires = input(&mut g, 160);
    let sibling_wires: Vec<_> = (0..16).map(|_| input(&mut g, 160)).collect();
    let hashes = Hashes::new(&mut g, &seed_wires).unwrap();
    let leaf = hashes.leaf0(&mut g, &sk_wires).unwrap();
    let root = hashes
        .root_from_leaf0(&mut g, &leaf, &sibling_wires)
        .unwrap();
    let mut inputs = bits(&[sk_seed, seed].concat());
    inputs.extend(bits(&siblings.concat()));
    let got = evaluate(g, &[leaf, root], &inputs);
    let leaf = answer::leaf0(sk_seed, seed);
    assert_eq!(got[0], bits(&leaf));
    assert_eq!(got[1], bits(&answer::root_from_leaf0(seed, leaf, siblings)));
}

#[test]
fn commitment_and_nk_match_the_plain_rust() {
    let (vote_round_id, seed, root, sk_seed) = ([0xc3u8; 32], fixed(50), fixed(51), fixed(52));
    let mut g = Builder::new().with_constant_folding();
    let round_wires = input(&mut g, 256);
    let seed_wires = input(&mut g, 160);
    let root_wires = input(&mut g, 160);
    let sk_wires = input(&mut g, 160);
    let commitment = relation::commitment(&mut g, &seed_wires, &root_wires).unwrap();
    let nk = relation::vote_nk(&mut g, &round_wires, &seed_wires, &root_wires, &sk_wires).unwrap();
    let mut inputs = bits(&vote_round_id);
    inputs.extend(bits(&[seed, root, sk_seed].concat()));
    let got = evaluate(g, &[commitment, nk], &inputs);
    let public_key: [u8; 40] = [seed, root].concat().try_into().unwrap();
    assert_eq!(got[0], bits(&answer::commitment(public_key)));
    assert_eq!(
        got[1],
        bits(&answer::vote_nk(vote_round_id, public_key, sk_seed))
    );
}

/// The whole binary circuit, evaluated without a proof. Its round ID input is 255 bits: the
/// top bit of the 32 round bytes is a constant zero.
#[test]
fn the_whole_binary_circuit_matches_the_plain_rust() {
    let vote_round_id =
        Fp::from_u128(0x1717_1717_1717_1717_1717_1717_1717_1717).square() + Fp::from(5);
    let witness = Witness {
        sk_seed: fixed(60),
        public_seed: fixed(61),
        siblings: core::array::from_fn(|i| fixed(70 + i as u8)),
        balance: 1,
        list_position: 0,
        list_siblings: [Fp::ZERO; LIST_DEPTH],
        g_d_x: Fp::ZERO,
        pk_d_x: Fp::ZERO,
        van_comm_rand: Fp::ZERO,
    };
    let (circuit, slots) = binary_circuit(&bound_cells().unwrap()).unwrap();
    assert_eq!(circuit.input_count(), 255 + 18 * 160);
    let evaluated = circuit
        .evaluate(&binary_inputs(vote_round_id, &witness))
        .unwrap();
    let leaf = answer::leaf0(witness.sk_seed, witness.public_seed);
    let root = answer::root_from_leaf0(witness.public_seed, leaf, witness.siblings);
    let public_key: [u8; 40] = [witness.public_seed, root].concat().try_into().unwrap();
    assert_eq!(
        read_bytes(&evaluated, &slots.commitment),
        answer::commitment(public_key)
    );
    assert_eq!(
        read_bytes(&evaluated, &slots.nk),
        answer::vote_nk(vote_round_id.to_repr(), public_key, witness.sk_seed)
    );
}
