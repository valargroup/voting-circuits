# Changelog

## Unreleased

## v0.6.1-rc.3 (2026-12-18)

### Changed

- Coordinate the release with voting circuits 0.16.1-rc.3. The default backend
  still uses Common 7.0.1-rc.3 and the LRZ backend is unchanged.

## v0.6.1-rc.2 (2026-12-16)

### Changed

- Pin the default voting backend to Common 7.0.1-rc.3. The LRZ backend is unchanged.

## v0.6.1-rc.1 (2026-12-15)

### Changed

- The default backend uses Common 7.0.1-rc.1.
  Wallets sharing Orchard and Halo2 types must use the same Common release.
  Circuit constraints and the LRZ backend are unchanged.

## v0.6.0

### Changed

- The default backend now uses Common 7.0.0 from crates.io.
  Applications passing Orchard or Halo2 values across crates must update
  those crates together. Wallet integrations can use `zakura-wallet-lib
  0.2.0-rc.2`. The LRZ backend and circuit constraints are unchanged.

## v0.5.0

### Changed

- Select the published Common 5.4.0 cryptography family for the default backend.
  The existing LRZ backend remains available with default features disabled.
- Default-backend public types now belong to Common 5 and cannot be mixed
  with the Common 4 types from facade 0.4. Wallet integrations must select
  the same Common family; `zakura-wallet-lib 0.1.0-rc9.7` supports it.

## v0.4.0

### Changed

- Select the published Common 4.0.0 cryptography family for the default backend.
  The existing LRZ backend remains available with default features disabled.
- Expose shared Orchard circuit components through `composition` and adapt
  protocol-owned canonical witness encodings at the circuit boundary.
- Key and note sampling helpers require cryptographic randomness on both backends.
- Default-backend public types now belong to Common 4 and cannot be mixed
  with the Common 3 types from facade 0.3. Wallet integrations must select
  the same Common family; `zakura-wallet-lib 0.1.0-rc9.2` supports it.
