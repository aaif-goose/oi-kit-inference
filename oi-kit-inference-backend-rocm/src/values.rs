//! Type identity of prepared text values on ROCm.
//!
//! The text session names this type for its prepared values. Capture and
//! intervention facts are attached to it (`CaptureWorkspace`,
//! `SpeculativeCapturePrimitives`) before the session mechanisms exist.

/// Prepared text tensor representations on ROCm.
#[derive(Clone, Copy, Debug, Default)]
pub struct RocmTextValues;
