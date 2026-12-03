#!/usr/bin/env python3
"""Independent test oracle for the suite 1 bridge.

This file implements sections 1 (encodings), 2 (share derivation) and 5
(bridge proof) of docs/suite1.md from the spec text, with its own Pallas
and P-521 arithmetic. It deliberately shares no code or structure with the
Rust implementation, so the two only agree when both follow the spec. It
uses the Python 3 standard library only.

Usage:
    python3 oracle.py generate PATH   write the vector file to PATH
    python3 oracle.py check PATH      regenerate and compare with PATH
"""

import hashlib
import json
import sys

# ---------------------------------------------------------------------------
# Curves in affine coordinates. The identity is None.
# ---------------------------------------------------------------------------


class Curve:
    """Short Weierstrass curve y^2 = x^3 + a*x + b over F_p with prime order n."""

    def __init__(self, p, a, b, n):
        self.p, self.a, self.b, self.n = p, a % p, b, n

    def add(self, s, t):
        if s is None:
            return t
        if t is None:
            return s
        p = self.p
        (x1, y1), (x2, y2) = s, t
        if x1 == x2:
            if (y1 + y2) % p == 0:
                return None
            lam = (3 * x1 * x1 + self.a) * pow(2 * y1, -1, p) % p
        else:
            lam = (y2 - y1) * pow(x2 - x1, -1, p) % p
        x3 = (lam * lam - x1 - x2) % p
        return (x3, (lam * (x1 - x3) - y1) % p)

    def mul(self, k, pt):
        """[k]pt for a non-negative integer k, by double-and-add."""
        acc = None
        for bit in bin(k)[2:] if k > 0 else "":
            acc = self.add(acc, acc)
            if bit == "1":
                acc = self.add(acc, pt)
        return acc


PALLAS = Curve(
    p=0x40000000000000000000000000000000224698FC094CF91B992D30ED00000001,
    a=0,
    b=5,
    n=0x40000000000000000000000000000000224698FC0994A8DD8C46EB2100000001,
)
Q = PALLAS.n

P521 = Curve(
    p=2**521 - 1,
    a=-3,
    b=0x0051953EB9618E1C9A1F929A21A0B68540EEA2DA725B99B315F3B8B489918EF109E156193951EC7E937B1652C0BD3BB1BF073573DF883D2C34F1EF451FD46B503F00,
    n=0x01FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFA51868783BF2F966B7FCC0148F709A5D03BB5C9B8899C47AEBB6FB71E91386409,
)
N = P521.n
G_P521 = (
    0x00C6858E06B70404E9CD9E3ECB662395B4429C648139053FB521F828AF606B4D3DBAA14B5E77EFE75928FE1DC127A2FFA8DE3348B3C1856A429BF97E7E31C2E5BD66,
    0x011839296A789A3BC0045C8A5FB42C7D1BD998F54449579B446817AFBD17273E662C97EE72995EF42640C550B9013FAD0761353C7086A272C24088BE94769FD16650,
)


def pallas_sqrt(v):
    """Square root in the Pallas base field (Tonelli-Shanks), or None."""
    p = PALLAS.p
    v %= p
    if v == 0:
        return 0
    if pow(v, (p - 1) // 2, p) != 1:
        return None
    s, t = 0, p - 1
    while t % 2 == 0:
        s, t = s + 1, t // 2
    z = 2
    while pow(z, (p - 1) // 2, p) != p - 1:
        z += 1
    m, c, r, u = s, pow(z, t, p), pow(v, (t + 1) // 2, p), pow(v, t, p)
    while u != 1:
        i, uu = 0, u
        while uu != 1:
            uu, i = uu * uu % p, i + 1
        b = pow(c, 1 << (m - i - 1), p)
        m, c, r, u = i, b * b % p, r * b % p, u * b * b % p
    return r


# ---------------------------------------------------------------------------
# docs/suite1.md section 1: encodings
# ---------------------------------------------------------------------------


def u32(v):
    return v.to_bytes(4, "little")


def lp(tag):
    return u32(len(tag)) + tag


def b2b(data, size):
    return hashlib.blake2b(data, digest_size=size).digest()


def to_scalar(data, length, modulus):
    """ToScalar_m: exactly `length` bytes read little-endian, reduced mod m."""
    assert len(data) == length
    return int.from_bytes(data, "little") % modulus


def to_scalar_q(data):
    return to_scalar(data, 64, Q)


def to_scalar_n(data):
    return to_scalar(data, 128, N)


def pallas_encode(pt):
    if pt is None:
        return bytes(32)
    x, y = pt
    return (x | ((y & 1) << 255)).to_bytes(32, "little")


def pallas_decode(data):
    """Strict Pallas decoding: 32 bytes, not the all-zero identity, x < p, on the curve."""
    if len(data) != 32 or data == bytes(32):
        return None
    raw = int.from_bytes(data, "little")
    sign, x = raw >> 255, raw & ((1 << 255) - 1)
    if x >= PALLAS.p:
        return None
    y = pallas_sqrt(x ** 3 + PALLAS.b)
    if y is None:
        return None
    if y & 1 != sign:
        y = PALLAS.p - y
    return (x, y)


def p521_encode(pt):
    x, y = pt
    return bytes([2 + (y & 1)]) + x.to_bytes(66, "big")


def p521_decode(data):
    """Strict SEC1: exactly 67 bytes, tag 0x02 or 0x03, x < p, on the curve."""
    if len(data) != 67 or data[0] not in (2, 3):
        return None
    p = P521.p
    x = int.from_bytes(data[1:], "big")
    if x >= p:
        return None
    rhs = (x ** 3 + P521.a * x + P521.b) % p
    y = pow(rhs, (p + 1) // 4, p)
    if y * y % p != rhs:
        return None
    if y & 1 != data[0] - 2:
        y = p - y
    return (x, y)


def ct_digest(a, b):
    digest = bytearray(b2b(lp(b"ShieldedVote-ct-v1") + a + b, 32))
    digest[31] &= 0x03
    return bytes(digest)


def ea_pk_digest(suite_id, round_key):
    return b2b(lp(b"ShieldedVote-eapk-v1") + u32(suite_id) + round_key, 32)


def statement_bytes(st, digest=None):
    """S. `digest` overrides ct_digest(A, B) only to build crafted vectors."""
    if digest is None:
        digest = ct_digest(st["a"], st["b"])
    return (
        u32(st["suite_id"])
        + st["round_id"]
        + u32(st["proposal_id"])
        + u32(st["vote_decision"])
        + st["nullifier"]
        + digest
        + st["commitment"]
        + st["a"]
        + st["b"]
        + st["round_key"]
    )


# Generators. G_v is Orchard's SpendAuthG and H_v is ValueCommitR, given by
# their compressed encodings (H_v's is quoted in docs/suite1.md section 1).
G_V = pallas_decode(bytes.fromhex("63c975b884721a8d0ca1707be30c7f0c5f445f3e7c188d3b06d6f128b32355b7"))
H_V = pallas_decode(bytes.fromhex("915a3c8868c6c30e2f8090ee45d76e4048208dea5b23664fbb09a40f5544f407"))

# ---------------------------------------------------------------------------
# docs/suite1.md section 2: share derivation
# ---------------------------------------------------------------------------


def share_prf(sk, domain, round_id, proposal_id, van, share_index, extra):
    data = sk + bytes([domain]) + round_id + proposal_id.to_bytes(8, "little") + van + bytes([share_index]) + extra
    return hashlib.blake2b(data, digest_size=64, person=b"ZcashVote_Expand").digest()


def derive_share(sk, round_id, proposal_id, van, share_index, suite_id, vote_decision, round_key, layout, v):
    y_pt = p521_decode(round_key)
    attempt = 0
    while True:
        extra = u32(suite_id) + u32(vote_decision) + round_key + bytes([layout]) + u32(v) + u32(attempt)
        prf = lambda domain: share_prf(sk, domain, round_id, proposal_id, van, share_index, extra)
        rho = to_scalar_q(prf(0x05))
        r = to_scalar_n(prf(0x06) + prf(0x07))
        p_pt = PALLAS.add(PALLAS.mul(v, G_V), PALLAS.mul(rho, H_V))
        b_pt = P521.add(P521.mul(v, G_P521), P521.mul(r, y_pt))
        if rho == 0 or r == 0 or p_pt is None or b_pt is None:
            attempt += 1
            continue
        a = p521_encode(P521.mul(r, G_P521))
        b = p521_encode(b_pt)
        return {
            "attempt": attempt,
            "rho": rho,
            "r": r,
            "commitment": pallas_encode(p_pt),
            "a": a,
            "b": b,
            "ct_digest": ct_digest(a, b),
        }


# ---------------------------------------------------------------------------
# docs/suite1.md section 5: bridge proof
# ---------------------------------------------------------------------------

NONCE_TAG = b"ShieldedVote-Bridge-nonce-v1"
EXPAND_TAG = b"ShieldedVote-Bridge-expand-v1"
CHALLENGE_TAG = b"ShieldedVote-Bridge-v1"


def nonce_commitments(k_v, k_rho, k_r, y_pt):
    t = PALLAS.add(PALLAS.mul(k_v, G_V), PALLAS.mul(k_rho, H_V))
    u = P521.mul(k_r, G_P521)
    w = P521.add(P521.mul(k_v, G_P521), P521.mul(k_r, y_pt))
    return t, u, w


def deterministic_nonces(v, rho, r, s, y_pt):
    attempt = 0
    while True:
        seed = b2b(lp(NONCE_TAG) + u32(v) + rho.to_bytes(32, "little") + r.to_bytes(66, "little") + s + u32(attempt), 64)
        expand = lambda j, b: b2b(lp(EXPAND_TAG) + seed + bytes([j, b]), 64)
        k_v = int.from_bytes(expand(0, 0), "little") % 2**238
        k_rho = to_scalar_q(expand(1, 0))
        k_r = to_scalar_n(expand(2, 0) + expand(2, 1))
        if None not in nonce_commitments(k_v, k_rho, k_r, y_pt):
            return k_v, k_rho, k_r
        attempt += 1


def challenge(s, t, u, w):
    # Identity U or W only appears in crafted vectors; 67 zero bytes stand in.
    enc = lambda pt: bytes(67) if pt is None else p521_encode(pt)
    return b2b(lp(CHALLENGE_TAG) + s + pallas_encode(t) + enc(u) + enc(w), 64)[:16]


def prove(v, rho, r, st, nonces=None, digest=None):
    """Bridge proof. `nonces` and `digest` override the spec only for crafted vectors."""
    s = statement_bytes(st, digest)
    y_pt = p521_decode(st["round_key"])
    k_v, k_rho, k_r = nonces or deterministic_nonces(v, rho, r, s, y_pt)
    c_bytes = challenge(s, *nonce_commitments(k_v, k_rho, k_r, y_pt))
    c = int.from_bytes(c_bytes, "little")
    z_v = k_v + c * v
    z_rho = (k_rho + c * rho) % Q
    z_r = (k_r + c * r) % N
    return c_bytes + z_v.to_bytes(30, "little") + z_rho.to_bytes(32, "little") + z_r.to_bytes(66, "little")


def verify(st, proof):
    """Returns "accept" or the first failed check, in docs/suite1.md section 5 order."""
    if len(proof) != 144:
        return "proof_length"
    for name in ("round_id", "nullifier"):
        if len(st[name]) != 32 or int.from_bytes(st[name], "little") >= PALLAS.p:
            return "invalid_field:" + name
    p_pt = pallas_decode(st["commitment"])
    if p_pt is None:
        return "invalid_field:commitment"
    points = {}
    for name in ("a", "b", "round_key"):
        points[name] = p521_decode(st[name])
        if points[name] is None:
            return "invalid_field:" + name
    c = int.from_bytes(proof[:16], "little")
    z_v = int.from_bytes(proof[16:46], "little")
    z_rho = int.from_bytes(proof[46:78], "little")
    z_r = int.from_bytes(proof[78:144], "little")
    if z_v >= 2**239 or z_rho >= Q or z_r >= N:
        return "response_out_of_range"
    t = PALLAS.add(PALLAS.add(PALLAS.mul(z_v, G_V), PALLAS.mul(z_rho, H_V)), PALLAS.mul((Q - c) % Q, p_pt))
    u = P521.add(P521.mul(z_r, G_P521), P521.mul((N - c) % N, points["a"]))
    w = P521.add(
        P521.add(P521.mul(z_v, G_P521), P521.mul(z_r, points["round_key"])),
        P521.mul((N - c) % N, points["b"]),
    )
    if t is None or u is None or w is None:
        return "identity_commitment"
    if challenge(statement_bytes(st), t, u, w) != proof[:16]:
        return "challenge_mismatch"
    return "accept"


# ---------------------------------------------------------------------------
# Vectors
# ---------------------------------------------------------------------------


def label_int(label, modulus):
    return int.from_bytes(b2b(label.encode(), 64), "little") % modulus


def label_fe(label):
    return label_int(label, PALLAS.p).to_bytes(32, "little")


def not_on_curve_x(curve, rhs_has_root):
    x = 1
    while rhs_has_root((x ** 3 + curve.a * x + curve.b) % curve.p):
        x += 1
    return x


def build_vectors():
    sk = bytes([0x42] * 32)
    round_id = label_fe("round id")
    van = label_fe("van commitment")
    proposal_id, vote_decision = 3, 1
    s_key = label_int("round key secret", N)
    y_pt = P521.mul(s_key, G_P521)
    round_key = p521_encode(y_pt)

    def derive(share_index, layout, v):
        return derive_share(sk, round_id, proposal_id, van, share_index, 1, vote_decision, round_key, layout, v)

    derivation_cases = [
        ("standard_share", 0, 0, 625),
        ("single_share_same_inputs", 0, 1, 625),
        ("standard_zero_share", 15, 0, 0),
    ]
    derivations = []
    for name, index, layout, v in derivation_cases:
        d = derive(index, layout, v)
        derivations.append(
            {
                "name": name,
                "inputs": {
                    "sk": sk.hex(),
                    "round_id": round_id.hex(),
                    "proposal_id": proposal_id,
                    "van_commitment": van.hex(),
                    "share_index": index,
                    "suite_id": 1,
                    "vote_decision": vote_decision,
                    "round_key": round_key.hex(),
                    "layout": layout,
                    "value": v,
                },
                "outputs": {
                    "attempt": d["attempt"],
                    "rho": d["rho"].to_bytes(32, "little").hex(),
                    "r": d["r"].to_bytes(66, "little").hex(),
                    "commitment": d["commitment"].hex(),
                    "a": d["a"].hex(),
                    "b": d["b"].hex(),
                    "ct_digest": d["ct_digest"].hex(),
                },
            }
        )

    def statement(d, rk=round_key):
        return {
            "suite_id": 1,
            "round_id": round_id,
            "proposal_id": proposal_id,
            "vote_decision": vote_decision,
            "nullifier": label_fe("share nullifier"),
            "commitment": d["commitment"],
            "a": d["a"],
            "b": d["b"],
            "round_key": rk,
        }

    def opened(v, rho, r, y=y_pt):
        """Commitment and ciphertext for an explicit opening, without retries."""
        p_pt = PALLAS.add(PALLAS.mul(v, G_V), PALLAS.mul(rho, H_V))
        a = p521_encode(P521.mul(r, G_P521))
        b = p521_encode(P521.add(P521.mul(v, G_P521), P521.mul(r, y)))
        return {"commitment": pallas_encode(p_pt), "a": a, "b": b, "rho": rho, "r": r}

    bridge = []

    def add(name, description, st, proof, witness=None):
        expected = verify(st, proof)
        entry = {
            "name": name,
            "description": description,
            "statement": {
                k: (v.hex() if isinstance(v, bytes) else v) for k, v in st.items()
            },
            "proof": proof.hex(),
            "expected": expected,
        }
        if witness is not None:
            v, rho, r = witness
            entry["witness"] = {
                "value": v,
                "rho": rho.to_bytes(32, "little").hex(),
                "r": r.to_bytes(66, "little").hex(),
            }
        bridge.append(entry)
        return expected

    # Honest proofs. The Rust prover must reproduce each byte for byte.
    honest = derive(0, 0, 625)
    st = statement(honest)
    proof = prove(625, honest["rho"], honest["r"], st)
    assert add("honest_standard", "Honest proof for a standard share.", st, proof, (625, honest["rho"], honest["r"])) == "accept"
    big = derive(1, 0, 2**30)
    st_big = statement(big)
    assert (
        add(
            "v_2pow30_accepted_standalone",
            "v = 2^30 passes the bridge alone; the composed path rejects it at ZKP2's 30-bit range check.",
            st_big,
            prove(2**30, big["rho"], big["r"], st_big),
            (2**30, big["rho"], big["r"]),
        )
        == "accept"
    )

    degenerate_rho = label_int("degenerate rho", Q)
    degenerate = opened(0, degenerate_rho, 1, G_P521)
    st_g = statement(degenerate, p521_encode(G_P521))
    assert st_g["round_key"] == st_g["a"] == st_g["b"]
    assert (
        add(
            "round_key_a_b_all_generator",
            "Y' = A = B = G' (s = 1, r = 1, v = 0). Nothing in the spec rejects it.",
            st_g,
            prove(0, degenerate_rho, 1, st_g),
            (0, degenerate_rho, 1),
        )
        == "accept"
    )

    # Each field of S changed under the honest proof.
    other = {
        "suite_id": 2,
        "round_id": label_fe("other round id"),
        "proposal_id": proposal_id + 1,
        "vote_decision": vote_decision + 1,
        "nullifier": label_fe("other share nullifier"),
        "commitment": pallas_encode(PALLAS.add(pallas_decode(st["commitment"]), G_V)),
        "a": p521_encode(P521.add(p521_decode(st["a"]), G_P521)),
        "b": p521_encode(P521.add(p521_decode(st["b"]), G_P521)),
        "round_key": p521_encode(P521.add(y_pt, G_P521)),
    }
    for field, value in other.items():
        changed = dict(st, **{field: value})
        assert add(f"changed_{field}", f"The verifier's {field} differs from the proven statement.", changed, proof) == "challenge_mismatch"
    flipped = bytearray(ct_digest(st["a"], st["b"]))
    flipped[0] ^= 1
    assert (
        add(
            "changed_ct_digest",
            "The proof was made over S with a different ct_digest than the one A and B hash to.",
            st,
            prove(625, honest["rho"], honest["r"], st, digest=bytes(flipped)),
        )
        == "challenge_mismatch"
    )

    # B encrypts v + q, which P cannot tell apart from v. The prover's integer
    # response for v fails the P-521 equation.
    b_plus_q = p521_encode(P521.add(P521.mul(625 + Q, G_P521), P521.mul(honest["r"], y_pt)))
    st_q = dict(st, b=b_plus_q)
    assert (
        add("v_plus_q_on_p521", "B encrypts v + q while P commits to v.", st_q, prove(625, honest["rho"], honest["r"], st_q))
        == "challenge_mismatch"
    )

    # Response bounds. With v = 0, z_v equals the prover's chosen k_v.
    zero = opened(0, label_int("bound rho", Q), label_int("bound r", N))
    st_zero = statement(zero)
    k_rho, k_r = label_int("bound k_rho", Q), label_int("bound k_r", N)
    assert (
        add(
            "z_v_max_accepted",
            "z_v = 2^239 - 1 is the largest accepted response.",
            st_zero,
            prove(0, zero["rho"], zero["r"], st_zero, nonces=(2**239 - 1, k_rho, k_r)),
        )
        == "accept"
    )
    assert (
        add(
            "z_v_at_bound",
            "z_v = 2^239 satisfies the equations but exceeds the bound.",
            st_zero,
            prove(0, zero["rho"], zero["r"], st_zero, nonces=(2**239, k_rho, k_r)),
        )
        == "response_out_of_range"
    )
    z_rho = int.from_bytes(proof[46:78], "little")
    z_r = int.from_bytes(proof[78:144], "little")
    assert (
        add(
            "z_rho_non_canonical",
            "z_rho + q encodes the same scalar but is not below q.",
            st,
            proof[:46] + (z_rho + Q).to_bytes(32, "little") + proof[78:],
        )
        == "response_out_of_range"
    )
    assert (
        add(
            "z_r_non_canonical",
            "z_r + n encodes the same scalar but is not below n.",
            st,
            proof[:78] + (z_r + N).to_bytes(66, "little"),
        )
        == "response_out_of_range"
    )
    # Exact bounds: the largest in-range response passes the range check and
    # fails only the challenge; the bound itself is out of range.
    for name, description, start, value, length, expected in [
        ("z_rho_q_minus_1", "z_rho = q - 1 is in range.", 46, Q - 1, 32, "challenge_mismatch"),
        ("z_rho_q", "z_rho = q is out of range.", 46, Q, 32, "response_out_of_range"),
        ("z_r_n_minus_1", "z_r = n - 1 is in range.", 78, N - 1, 66, "challenge_mismatch"),
        ("z_r_n", "z_r = n is out of range.", 78, N, 66, "response_out_of_range"),
    ]:
        tampered = proof[:start] + value.to_bytes(length, "little") + proof[start + length :]
        assert add(name, description, st, tampered) == expected
    assert (
        add(
            "c_zero",
            "c = 0 reaches the recomputation, where -[0]X is the identity term, and fails the challenge.",
            st,
            bytes(16) + proof[16:],
        )
        == "challenge_mismatch"
    )

    # Identity and malformed inputs.
    identity_p = opened(0, 0, label_int("identity r", N))
    st_identity = statement(identity_p)
    assert st_identity["commitment"] == bytes(32)
    assert (
        add(
            "v_zero_rho_zero",
            "v = 0 with rho = 0 makes P the identity, which is rejected.",
            st_identity,
            prove(0, 0, identity_p["r"], st_identity),
        )
        == "invalid_field:commitment"
    )
    pallas_bad_x = not_on_curve_x(PALLAS, lambda v: pallas_sqrt(v) is not None)
    p521_bad_x = not_on_curve_x(P521, lambda v: pow(v, (P521.p - 1) // 2, P521.p) in (0, 1))
    a_x = st["a"][1:]
    a_pt = p521_decode(st["a"])
    malformed = [
        ("round_id_non_canonical", "round_id", PALLAS.p.to_bytes(32, "little")),
        ("nullifier_non_canonical", "nullifier", PALLAS.p.to_bytes(32, "little")),
        ("commitment_x_not_canonical", "commitment", PALLAS.p.to_bytes(32, "little")),
        ("commitment_not_on_curve", "commitment", pallas_bad_x.to_bytes(32, "little")),
        ("commitment_wrong_length", "commitment", st["commitment"][:31]),
        ("a_67_zero_bytes", "a", bytes(67)),
        ("a_sec1_identity", "a", bytes(1)),
        ("a_compact", "a", bytes([5]) + a_x),
        ("a_uncompressed", "a", bytes([4]) + a_x + a_pt[1].to_bytes(66, "big")),
        ("a_x_not_canonical", "a", bytes([2]) + P521.p.to_bytes(66, "big")),
        ("a_not_on_curve", "a", bytes([2]) + p521_bad_x.to_bytes(66, "big")),
    ]
    for name, field, value in malformed:
        assert add(name, f"Malformed or identity {field}.", dict(st, **{field: value}), proof) == "invalid_field:" + field

    # Wrong proof length.
    assert add("proof_too_short", "143-byte proof.", st, proof[:143]) == "proof_length"

    # A recomputed T, U or W at the identity is rejected before hashing.
    k_r_w = (-pow(s_key, -1, N)) % N
    for name, nonces in [
        ("t_identity", (0, 0, k_r)),
        ("u_identity", (1, k_rho, 0)),
        ("w_identity", (1, k_rho, k_r_w)),
    ]:
        crafted = prove(625, honest["rho"], honest["r"], st, nonces=nonces)
        assert add(name, f"Crafted nonces make {name[0].upper()} the identity.", st, crafted) == "identity_commitment"

    return {
        "description": "Suite 1 bridge vectors (docs/suite1.md sections 1, 2, 5), generated by tools/bridge-oracle/oracle.py.",
        "constants": {
            "g_v": pallas_encode(G_V).hex(),
            "h_v": pallas_encode(H_V).hex(),
            "g_p521": p521_encode(G_P521).hex(),
            "round_key": round_key.hex(),
            "ea_pk_digest": ea_pk_digest(1, round_key).hex(),
        },
        "share_derivation": derivations,
        "bridge": bridge,
    }


def render(vectors):
    return json.dumps(vectors, indent=2) + "\n"


def main(argv):
    if len(argv) != 3 or argv[1] not in ("generate", "check"):
        sys.exit(__doc__)
    text = render(build_vectors())
    if argv[1] == "generate":
        with open(argv[2], "w") as f:
            f.write(text)
        return
    with open(argv[2]) as f:
        if f.read() != text:
            sys.exit(f"{argv[2]} differs from the oracle's output")
    print(f"{argv[2]} matches the oracle")


if __name__ == "__main__":
    main(sys.argv)
