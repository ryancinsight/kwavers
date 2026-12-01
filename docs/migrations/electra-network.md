# Electra network and board 0.9.2 migration

The Electra 0.9.2 switch changes the provider revision of the public
`kwavers_driver::geom::{Point, Nm}` re-exports from `electra-board` 0.6.1 to
0.9.2. These types are distinct Rust identities even though their source
layout is unchanged. A caller that keeps the old `electra-board` dependency
cannot pass its `Point` or `Nm` values to the new driver API.

Update every direct `electra-board` and `electra-network` dependency to the
same 0.9.2 revision and rebuild all downstream crates. After that unification,
existing `Point` and `Nm` call sites work without a conversion wrapper. No
alias, duplicate type, or compatibility shim is provided.

The driver still adds conductance stamps locally and delegates only the
ordered relaxation sweep. The 495 driver library tests cover the migration,
including the six IR-drop oracle cases.
