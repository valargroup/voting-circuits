# Suite 1 Share Encryption

Suite 1 keeps every Halo2 proof on Pallas. It encrypts vote shares with
ElGamal on P-521, so recorded ciphertexts stay sealed after a break of
~256-bit curves. A Pedersen commitment on Pallas plus a bridge proof ties each
ciphertext to the range-checked share. Sections 1, 2 and 5 are a byte-exact
contract, checked by the independent oracle in `tools/bridge-oracle` and the
vectors in `test-vectors/suite1_bridge_v1.json`.

## 1. Notation and encodings

This is the byte-level reference the test vectors are built from.

**Groups**

- **Pallas** has scalar order `q` (about 2^254) and base field `p`.
  - `G_v = SpendAuthG`, multiplied by 30-bit values through
    `SpendAuthGFixedBase30Config`.
  - `H_v = ValueCommitR`, an existing full-width Orchard fixed base in
    `OrchardFixedBasesFull`. Its compressed encoding is
    `915a3c8868c6c30e2f8090ee45d76e4048208dea5b23664fbb09a40f5544f407`,
    from `GENERATOR` in Orchard's `value_commit_r.rs`.
  - The two have independent derivations (`"z.cash:Orchard"/"G"` and
    `"z.cash:Orchard-cv"/"r"`). Orchard's own value term uses
    `ValueCommitV`.
- **P-521** has order `n` and standard generator `G'`. The round key is
  `Y' = [s]G'`.

**Integers and scalars**

- Integers are unsigned little-endian. `u8`, `u32le` and `u64le` are 1, 4
  and 8 bytes.
- `LE(b)` is the unsigned little-endian integer of `b`.
- `ToScalar_m(b) = LE(b) mod m`, taking exactly 64 bytes for `q` and exactly
  128 bytes for `n`.
- Wire scalars are 32 bytes LE (Pallas) and 66 bytes LE (P-521). `p521` and
  `nistec` take big-endian, so reverse the bytes at that boundary.
- RustCrypto `p521` has no wide reduction, so the Rust side reduces
  128-byte inputs with its own big-integer code.

**Points**

- **Pallas** points are 32-byte compressed, as in suite 0. Check for the
  all-zero identity encoding before decoding.
- **P-521** points are exactly 67 bytes, first byte `0x02` or `0x03`. Check
  that before decoding. Rust's `sec1` and `primeorder` also accept compact
  `0x05` and 67 zero bytes. Don't use `p521::CompressedPoint`, which is sized
  as 66 bytes.
- Reject the identity for every input point.

**Framing and hashes**

- `LP(x) = u32le(byte_length(x)) || x`. Every hash input starts with
  `LP(ASCII(tag))`.
- All hashes are unpersonalized BLAKE2b (RFC 7693). The exception is the
  suite 0 share PRF in section 2, which keeps its `ZcashVote_Expand`
  personalization.

**The statement bytes `S`**, taken from authenticated round data and chain
state:

```text
S = u32le(suite_id) || round32 || u32le(proposal_id) ||
    u32le(vote_decision) || nullifier32 || digest32 ||
    P32 || A67 || B67 || Y67
```

- `round32` and `nullifier32` are canonical 32-byte LE Pallas base field
  elements.
- `digest32 = BLAKE2b-256(LP("ShieldedVote-ct-v1") || A67 || B67)`, with
  `digest32[31] &= 0x03` applied. Those masked bytes are also `ct_digest`,
  the circuit's field element (read LE).
- `chain_id` is left out on purpose. The round id and that round's freshly
  generated `Y'` already pin a statement to one chain. No signed config
  carries a chain id.
- On chain, `share_commitment` is the compressed `P`, never the inner Poseidon
  share hash.

## 2. Per-share derivation

`PRF(domain, extra)` is suite 0's personalized BLAKE2b-512 share PRF
(`vote_share_prf` in `src/vote_proof/builder.rs`), with its existing fields
unchanged:

- spending key,
- domain byte,
- round,
- proposal,
- VAN commitment,
- share index,

and `extra` appended:

```text
extra = u32le(suite_id) || u32le(vote_decision) || Y67 ||
        u8(layout) || u32le(v_i) || u32le(attempt)
```

- **Layout.** `layout` is `0` for the standard 16-share split and `1` for
  last-moment single-share mode. The two layouts must never reuse `rho` or
  `r`. If they did, subtracting across layouts would reveal every standard
  share.
- **New domain bytes:** `0x05` for `rho`, `0x06` for the low half of `r` and
  `0x07` for the high half. Bytes `0x00` to `0x04` are already taken.

```text
rho_i        = ToScalar_q(PRF(0x05, extra))
r_i          = ToScalar_n(PRF(0x06, extra) || PRF(0x07, extra))     // low half first
P_i          = [v_i]G_v + [rho_i]H_v
A_i          = [r_i]G'
B_i          = [v_i]G' + [r_i]Y'
ct_digest_i  = digest32 over (A_i, B_i)
share_comm_i = Poseidon(blind_i, P_i.x, P_i.y, ct_digest_i)
```

**Retries.** `attempt` starts at 0. Increment it if `rho_i` or `r_i` is zero,
or if `P_i` or `B_i` is the identity. Zero-valued shares are legal.

**`rho_i` in the circuit.** It enters as a full-width `ScalarFixed`. The
circuit doesn't force it to be nonzero or canonical. That's harmless because
it's used nowhere else and the chain rejects an identity `P`.

**Before broadcasting the cast**, the wallet checks `Y'` against the
authenticated round key. It builds the bridges it will send (all 16
normally, and only share 0 in last-moment mode) and verifies them. It
confirms the commitments reconstruct the signed vote commitment, and
persists enough data to rebuild every helper request. After the cast
confirms, it attaches the tree position and Merkle path, which only exist
then.

## 3. ZKP2'

ZKP2' is the suite 1 vote proof, in `vote_proof_suite1`. The suite 1
circuits are new modules next to suite 0's `vote_proof` and `share_reveal`,
which stay so old rounds can still be verified.

- **Condition 11** becomes `P_i = [v_i]G_v + [rho_i]H_v`. That's the 30-bit
  gadget for `v_i`, plus a full-width `ValueCommitR` multiply for `rho_i`.
  ZKP2's 16 variable-base multiplies by `ea_pk` and its 16 `[r]G` multiplies
  go away.
- **The `v_i` cell** used in the multiply is copy-constrained to the cell
  that's range-checked and summed.
- **Condition 10** becomes
  `share_comm_i = Poseidon(blind_i, P_i.x, P_i.y, ct_digest_i)`.
- **`ea_pk` leaves the public inputs.** In its place:
  - The cast message carries
    `ea_pk_digest = BLAKE2b-256(LP("ShieldedVote-eapk-v1") || u32le(suite_id) || Y67)`.
  - The wallet derives it from the key it actually encrypted with.
  - It's bound into the suite 1 single, batch and combined cast signatures
    (`x/vote/types/sighash.go` on the chain).
  - The chain's ante handler compares it with the round.
- **Rows.** ZKP2' uses 1,924 of 2,048 rows at `K = 11`, against ZKP2's
  2,015.

## 4. ZKP3'

ZKP3' is the suite 1 share reveal proof, in `share_reveal_suite1`.

- **Public inputs:** `share_nullifier`, `P.x`, `P.y`, `ct_digest`,
  `proposal_id`, `vote_decision`, `vote_comm_tree_root`,
  `voting_round_id`.
- **It proves** `Poseidon(blind, P.x, P.y, ct_digest) == share_comms[share_index]`,
  plus ZKP3's membership and nullifier conditions.
- **The chain computes `ct_digest`** from the revealed `(A, B)`, and
  decompresses `P` from the same `share_commitment` bytes it gives the bridge
  verifier.
- **Rows.** ZKP3' uses 936 of 1,024 rows at `K = 10`, against ZKP3's 976.

## 5. Bridge proof

**What it proves.** The bridge alone doesn't prove the 30-bit range. Its
guarantee is about the composed system. For a counted share:

- ZKP2' extracts an opening of `P` with `v` in `[0, 2^30)`.
- Poseidon binding and ZKP3' tie the revealed `P` and `ct_digest` to that
  cast.
- The chain supplies `Y'`.

Under those conditions, `(A, B)` encrypts that same `v`.

**Parameters.** `l_v = 30`, `l_c = 128`, `l_s = 80`. The nonce bound is
`Z = 2^238`, and the response bound is `z_v < 2^239`.

**Prove.** Nonces are deterministic. With the full secret witness and the
full statement in the seed, the same statement always gives the same proof,
and any change to the statement changes every nonce. Retries and recovery then
rebuild identical proofs.

```text
seed  = BLAKE2b-512(LP("ShieldedVote-Bridge-nonce-v1") ||
                    u32le(v) || rho32le || r66le || S || u32le(attempt))
E(j, b) = BLAKE2b-512(LP("ShieldedVote-Bridge-expand-v1") || seed || u8(j) || u8(b))
k_v   = LE(E(0, 0)) mod 2^238
k_rho = ToScalar_q(E(1, 0))
k_r   = ToScalar_n(E(2, 0) || E(2, 1))        // 128 bytes. One block would bias k_r
T = [k_v]G_v + [k_rho]H_v
U = [k_r]G'
W = [k_v]G' + [k_r]Y'
if T, U or W is the identity: attempt += 1 and start again
h = BLAKE2b-512(LP("ShieldedVote-Bridge-v1") || S || T32 || U67 || W67)
c = LE(h[0..16])
z_v   = k_v + c*v                             (integer)
z_rho = k_rho + c*rho mod q
z_r   = k_r + c*r mod n
proof = h[0..16] || z_v as 30 bytes LE || z_rho as 32 bytes LE || z_r as 66 bytes LE
```

The proof is exactly 144 bytes.

**Verify**

1. **Check the inputs.**
   - The proof is 144 bytes.
   - `P`, `A`, `B` and `Y'` follow the section 1 rules, and none is the
     identity.
   - Parse `z_v` once and check `z_v < 2^239`. Then encode that same integer
     as 32 bytes LE for Pallas and 66 bytes BE for P-521.
   - Check `z_rho < q` and `z_r < n`.
   - Zero values of `c`, `z_v`, `z_rho` and `z_r` are allowed.
2. **Recompute.**
   - `T = [z_v]G_v + [z_rho]H_v - [c]P`
   - `U = [z_r]G' - [c]A`
   - `W = [z_v]G' + [z_r]Y' - [c]B`

   Compute `-[c]X` as `[(n - c) mod n]X`. Reject an identity `T`, `U` or `W`.
3. **Accept** if `LE(h[0..16])` over the recomputed values equals `c`.

**Soundness.** Take two accepting transcripts with challenges `c != c'`.
Let `dc = c - c'`, so `|dc| < 2^128`. Let `dz_v = z_v - z_v'`, so
`|dz_v| < 2^239`.

1. Knowledge soundness of ZKP2' and ZKP3' extracts the opening `(v, rho)` that
   ZKP2' checked.
2. Pedersen binding, with no known relation between `SpendAuthG` and
   `ValueCommitR`, gives `dz_v = dc*v mod q`.
3. `|dz_v - dc*v| < 2^239 + 2^158 < q`, so that's equality over the
   integers.
4. `dc` is invertible mod `n`. So `A = [r*]G'` and `B = [v]G' + [r*]Y'`.

Assumptions:

- knowledge soundness of ZKP2' and ZKP3',
- Poseidon collision resistance through the share hash, the vote commitment
  and the Merkle path,
- both verifiers decode the same bytes,
- Pallas discrete logs,
- Fiat-Shamir in the random oracle model.

The 250-bit `ct_digest` (about 2^125 collision resistance) only serves to fix
the exact ciphertext bytes at cast. P-521 hardness isn't needed for soundness.

**Zero knowledge.**

- Statistical distance is under 2^-80 per proof and 2^-76 across 16, with
  ideal nonces. Deterministic nonces add a reliance on BLAKE2b as a PRF.
- A Pallas discrete-log solver learns only `v + h*rho`.
- `v` rests on P-521 DDH and the PRF-derived blinding.

**Where it runs.** The wallet proves and verifies before casting. The helper
verifies at intake, synchronously in `POST /shares`, together with the digest
and the selected share against the committed tree leaf, and returns 400 on
failure. The chain verifies in the ante handler before counting.

**Implementations.** The production implementation is the Rust `suite1`
module. Wallets use it to prove, and the chain verifies with
`verify_bridge_bytes` through the FFI it already uses for Halo2. A separate,
independently
written test oracle (`tools/bridge-oracle/oracle.py`) and shared vectors
(`test-vectors/suite1_bridge_v1.json`) catch disagreements. The vectors
include:

- `v = 2^30` accepted alone but rejected by the composed path,
- `v + q` on the P-521 side,
- each field of `S` changed,
- every bound,
- malformed and identity points,
- `v = 0` with `rho = 0`,
- `Y' = A = B = G'`,
- a wrong length.

**Cost**

- Up to 176 P-521 multiplies per standard vote on the wallet, and far fewer
  in last-moment mode. That's about 76 ms on an M3 Ultra (estimated).
- About 3 ms per reveal on the chain.
