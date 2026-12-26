/// Error returned when compiling the key or creating a proof fails. Hinoki reports both as text.
#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ProveError {
    /// The circuit or its key could not be built.
    Keygen(String),
    /// Hinoki rejected the inputs, or the witness does not satisfy the circuit.
    Hinoki(String),
}

impl core::fmt::Display for ProveError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            ProveError::Keygen(error) => write!(f, "Hinoki key generation failed: {error}"),
            ProveError::Hinoki(error) => write!(f, "Hinoki proof creation failed: {error}"),
        }
    }
}

impl std::error::Error for ProveError {}
