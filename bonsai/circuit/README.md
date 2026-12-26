# Bonsai Delegation Circuit (ZKP 1 for Bonsai addresses)

A single Hinoki proof of all 9 conditions of the Bonsai delegation ZKP. It delegates the exact
balance of one Bonsai (ZPQ-B2SB-160) address and mints the same `van_comm` as the
[Ironwood delegation circuit](../../src/delegation/README.md), so ZKP 2 and ZKP 3 are unchanged.

Two circuits share one proof. A binary circuit holds the BLAKE2 hashes (conditions 1, 2, 3 and
5). A Halo 2 circuit at K=11 (2,048 rows) holds the Poseidon hashes (conditions 4, 6, 7, 8 and
9). Five Pallas cells are bound to bits of the binary circuit.

**Public inputs:** 5 field elements.

**Status:** experimental. Hinoki's soundness and zero-knowledge analysis is incomplete, and this
circuit has not had an outside review. Use made-up keys only.

**Authoritative hash sources:** this README is explanatory. The in-tree source of truth for the
hash preimages is `../src/lib.rs` for the Bonsai hashes and `nk`, and `../src/delegation.rs` for
the address list, `gov_null` and `van_comm`. The domain tags and the `nk` personalization are
registered in `../../src/domain_tags.rs`.

## Inputs

- Public (5 field elements)
   * **vote_round_id** (offset 0): the vote round identifier — prevents cross-round replay.
   * **list_root** (offset 1): the root of the round's address list.
   * **gov_null** (offset 2): the address's governance nullifier for this round.
   * **van_comm** (offset 3): the governance commitment.
   * **ctx** (offset 4): the message tag, a field element chosen by the caller.

- Private (Bonsai key — conditions 1–3 and 5)
   * **SK.seed**: the 20-byte secret every one-time key of the address comes from.
   * **S**: the 20-byte public seed, the first half of the public key.
   * **siblings**: the 16 siblings of leaf 0 in the top tree, 20 bytes each.

- Private (address list — conditions 4 and 7)
   * **balance**: the balance of the list entry, in ballots.
   * **list_position**: the position of the entry.
   * **list_siblings**: Poseidon Merkle authentication path (28 siblings).

- Private (governance — condition 8)
   * **g_d_x**, **pk_d_x**: x-coordinates of the voting hotkey address.
   * **van_comm_rand**: a random blinding factor for the governance commitment.

- Internal wires (not public inputs, not free witnesses)
   * **leaf**: derived in condition 1, consumed by condition 2.
   * **root**: derived in condition 2, consumed by conditions 3 and 5.
   * **commitment**: derived in condition 3, consumed by condition 4.
   * **nk**: derived in condition 5, consumed by condition 6.

## Public Input Provenance

The circuit proves statements relative to the public inputs supplied by the verifier; it does
not authenticate where those inputs came from.

**Ledger-state anchor:** `list_root` must come from the voting round, not from the prover. The
circuit cannot see how the list was built: that every balance is the address's total at the
snapshot, and that no address appears twice, are properties of the list. `AddressList` refuses
repeated addresses.

**Session parameters:** `vote_round_id` is pinned by the governance session. The verifier
recomputes `ctx` from the message it received.

**Encoding:** a verifier that receives public inputs as bytes must refuse any that is not a
canonical 32-byte little-endian field element. `Instance::from_bytes` does.

## 1. Leaf Integrity

Purpose: prove knowledge of `SK.seed`, by deriving a one-time public key from it.

```
secret_i = F(address(5, 0, i, 0), SK.seed)
end_i    = F applied 7 times to secret_i, at address(0, 0, i, step)
leaf     = T(address(1, 0, 0, 0), end_0 .. end_52)
```

Where:
- **F(A, X)**: the first 20 bytes of `BLAKE2s-256(S || 44 zero bytes || A || X)`.
- **T(A, X)**: the first 20 bytes of `BLAKE2b-512(S || 108 zero bytes || A || X)`.
- **address(type, a, b, c)**: the 22-byte Bonsai hash address at layer 2, tree 0.

One leaf is enough: every one-time key of the address comes from the same `SK.seed`.

**Constructions:** `blake2b::binary::temporary::Prefix`.

## 2. Root Integrity

Purpose: prove that the leaf belongs to the address's public key.

```
node_0 = leaf
node_j = H(address(2, 0, j, 0), node_(j-1), sibling_(j-1))    for j = 1..16
root   = node_16
```

Where:
- **H(A, L, R)**: the first 20 bytes of `BLAKE2s-256(S || 44 zero bytes || A || L || R)`.

The leaf is at position 0, so the running node is always the left input. All 440 calls of F and
H share one compressed block for `S`.

**Constructions:** `blake2b::binary::temporary::Prefix`.

## 3. Address Integrity

Purpose: derive the commitment that a Bonsai address encodes. It stays private.

```
commitment = BLAKE2b-256("ZcashIP273Script", 0x28 || S || root || 0xba)
```

**Constructions:** `blake2b::binary::hash_unassigned`.

## 4. Address List Membership

Purpose: prove that the address is on the round's list with this balance, without revealing
which entry it is.

```
leaf = Poseidon("bonsai address list leaf", commitment_lo, commitment_hi, balance)
node = Poseidon(left, right)    for 28 levels
node == list_root
```

Where:
- **commitment_lo**, **commitment_hi**: bytes 0..16 and 16..32 as little-endian integers. Both
  cells are bound to the bits of condition 3.
- **balance**: the same cell as conditions 7 and 8.

A private bit at each level says which side the running node is on. The node hash and the empty
leaf are those of `vote-commitment-tree`.

**Constructions:** `Pow5Chip`, `CondSwapChip`.

## 5. Nullifier Key Integrity

Purpose: derive a nullifier key that only the holder of `SK.seed` can compute.

```
nk = BLAKE2s-256("ZVoteNk1", vote_round_id || S || root || SK.seed)
```

The round ID's 255 bits are bound to the public cell, and bit 255 is a constant zero. Hinoki
compares every binding of a 255-bit cell with the Pallas modulus, so `vote_round_id + p` is not
a second encoding that would give a second `nk`.

**Constructions:** `blake2b::binary::hash_256s`.

## 6. Governance Nullifier Integrity

Purpose: publish a nullifier that prevents double-delegation without revealing the address.

```
gov_null = Poseidon("bonsai governance nullifier", nk_lo, nk_hi, vote_round_id)
```

An address has one `gov_null` per round. The circuit is stateless, so the chain must accept each
nullifier once.

**Constructions:** `Pow5Chip`.

## 7. Balance Range

Purpose: enforce a balance of at least one ballot and at most `2^30`.

```
balance = balance_minus_one + 1,    balance_minus_one < 2^30
```

`balance_minus_one` is in a column that Hinoki stores 30 bits wide. The Ironwood circuit uses the
same bounds for `num_ballots`. Rounding zatoshi down to ballots happens when the list is built.

**Constructions:** `require_advice_width`.

## 8. Gov Commitment Integrity

Purpose: bind the delegated weight, hotkey address and authority into the public commitment that
the vote proof opens.

```
van_comm_core = Poseidon(DOMAIN_VAN, g_d_x, pk_d_x, balance, vote_round_id, MAX_PROPOSAL_AUTHORITY)
van_comm = Poseidon(van_comm_core, van_comm_rand)
```

Where:
- **DOMAIN_VAN**, **MAX_PROPOSAL_AUTHORITY**: `0` and `2^51 - 1`, constants of the circuit.
- **balance**: the cell hashed in condition 4, so the VAN holds exactly the listed balance.
- **g_d_x**, **pk_d_x**: free witnesses. The circuit does not show they belong to an address. ZKP 2
  (condition 3) checks the full address against the voting key before the VAN can be spent, so a
  wrong pair only makes a VAN that nobody can spend.

**Out-of-circuit helper:** `voting_circuits::delegation::van_commitment_hash`.

**Constructions:** `Pow5Chip`.

## 9. Message Binding

Purpose: tie the proof to one message. Bonsai delegations carry no spend authorization
signature, so this takes its place.

`ctx` is a public input copied into a cell. The proof verifies only with the `ctx` it was made
for.

## Tests

- `../tests/answer_key.rs`: the plain Rust against the published `zpq-blake2-160` crate.
- `../tests/delegation.rs`: the address list tree against `vote-commitment-tree`, the list rules
  and the nullifier.
- `tests/gadgets.rs`: each binary gadget against the plain Rust.
- `tests/proofs.rs`: real proofs, wrong witnesses, wrong public inputs and the key fingerprint.
- `tests/valar_vote.rs`: a Bonsai VAN spent in ZKP 2, with the right balance and with wrong ones.

```
cd bonsai && cargo test --release --workspace
```

Wrong inputs are tried through Hinoki's own prover. No test builds a proof with a modified one.

## Cost

Measured on an Apple M4 Pro with `cargo bench -p bonsai-vote-circuit`.

| Key generation | Prove | Verify | Proof |
|---|---|---|---|
| 4.3 s | 0.54 s | 0.19 s | 71 KB |

## FAQ

- **"Why Hinoki and not Halo 2?"** — Conditions 1 and 2 take 440 BLAKE2s hashes. BLAKE2 works on
  bits, which cost far less in a binary circuit.

- **"Why a separate workspace?"** — Hinoki needs Zakura Common 8, and `voting-circuits` is on 7.

- **"Where do Hinoki's settings come from?"** — `OPENING_PROFILE` is the one the Orchard recovery
  proof in Zakura Common uses.

- **"Can one address get two nullifiers?"** — Only by finding two values of `SK.seed` with the
  same root, a collision in Bonsai's 20-byte hashes. That is about 2^80 hashes.
