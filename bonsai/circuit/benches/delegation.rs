//! Key generation, proving and verifying of the Bonsai delegation circuit, on made-up inputs.

use bonsai_vote::delegation::{gov_null_hash, van_commitment_hash, AddressList};
use bonsai_vote_circuit::{Instance, Key, Witness};
use criterion::{criterion_group, criterion_main, Criterion};
use ff::PrimeField;
use pasta_curves::pallas::Base as Fp;

/// A voter whose address is the only one on the list.
fn build_test_case() -> (Instance, Witness) {
    let (sk_seed, public_seed, siblings) = ([1; 20], [2; 20], [[3; 20]; 16]);
    let leaf = bonsai_vote::leaf0(sk_seed, public_seed);
    let root = bonsai_vote::root_from_leaf0(public_seed, leaf, siblings);
    let public_key = [public_seed, root].concat().try_into().unwrap();
    let balance = 5000;
    let list = AddressList::new(vec![(bonsai_vote::commitment(public_key), balance)]).unwrap();
    let path = list.path(0);
    let [vote_round_id, g_d_x, pk_d_x, van_comm_rand, ctx] = [4, 5, 6, 7, 8].map(Fp::from);

    let nk = bonsai_vote::vote_nk(vote_round_id.to_repr(), public_key, sk_seed);
    let instance = Instance {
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
        ctx,
    };
    let witness = Witness {
        sk_seed,
        public_seed,
        siblings,
        balance,
        list_position: path.position,
        list_siblings: path.siblings,
        g_d_x,
        pk_d_x,
        van_comm_rand,
    };
    (instance, witness)
}

fn criterion_benchmark(c: &mut Criterion) {
    let (instance, witness) = build_test_case();
    let key = Key::cached().unwrap();
    let proof = key.prove(&instance, &witness).unwrap();
    assert!(key.verify(&instance, &proof));
    eprintln!("bonsai delegation proof bytes: {}", proof.len());

    let mut group = c.benchmark_group("bonsai-delegation");
    group.sample_size(10);
    group.bench_function("keygen", |b| b.iter(|| Key::compile().unwrap()));
    group.bench_function("prove", |b| {
        b.iter(|| key.prove(&instance, &witness).unwrap())
    });
    group.bench_function("verify", |b| {
        b.iter(|| assert!(key.verify(&instance, &proof)))
    });
}

criterion_group!(benches, criterion_benchmark);
criterion_main!(benches);
