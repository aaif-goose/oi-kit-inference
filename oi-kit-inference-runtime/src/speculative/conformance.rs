//! Scoped numerical reference and raw score collection for execution conformance.
use oi_kit_inference_core::decoding::AttentionInvocation;
use std::cell::RefCell;

type Canvas = (AttentionInvocation, Vec<f32>);

struct Recording {
    materialize: bool,
    joined_layers: usize,
    canvases: Vec<Canvas>,
}

thread_local! {
    static RECORDING: RefCell<Option<Recording>> = const { RefCell::new(None) };
}

/// Runs a fixture on this thread, recording each raw position-score canvas before sampling.
/// The resident reference explicitly concatenates retained and transient K/V for dense attention.
pub fn record<R>(materialize: bool, run: impl FnOnce() -> R) -> (R, Vec<Canvas>) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            RECORDING.take();
        }
    }
    RECORDING.with_borrow_mut(|slot| {
        assert!(slot.is_none(), "refinement recordings cannot nest");
        *slot = Some(Recording {
            materialize,
            joined_layers: 0,
            canvases: Vec::new(),
        });
    });
    let _reset = Reset;
    let result = run();
    (result, RECORDING.take().unwrap().canvases)
}

/// Whether the active fixture requests an explicitly materialized resident reference.
pub fn materialize_history() -> bool {
    RECORDING.with_borrow(|slot| slot.as_ref().is_some_and(|r| r.materialize))
}

pub(crate) fn joined_layer() {
    RECORDING.with_borrow_mut(|slot| slot.as_mut().unwrap().joined_layers += 1);
}

pub(super) fn observe<E>(
    invocation: AttentionInvocation,
    scores: impl FnOnce() -> Result<Vec<f32>, E>,
) -> Result<(), E> {
    RECORDING.with_borrow_mut(|slot| {
        if let Some(recording) = slot {
            assert_eq!(
                recording.joined_layers > 0,
                recording.materialize,
                "fixture must exercise the selected history read for each canvas"
            );
            recording.joined_layers = 0;
            recording.canvases.push((invocation, scores()?));
        }
        Ok(())
    })
}

thread_local! {
    static PUBLICATION_COPIES: std::cell::Cell<Option<usize>> = const { std::cell::Cell::new(None) };
}

/// Runs the normal target and draft on their selected devices with a dense copy
/// of each published attention operand. Returns the number of publisher pairs.
pub fn with_dense_publications<R>(run: impl FnOnce() -> R) -> (R, usize) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            PUBLICATION_COPIES.set(None);
        }
    }
    assert!(PUBLICATION_COPIES.replace(Some(0)).is_none());
    let _reset = Reset;
    let result = run();
    (result, PUBLICATION_COPIES.get().unwrap())
}

pub(crate) fn reference_publication<T: oi_kit_inference_nn::Tensor>(
    read: &oi_kit_inference_nn::RetainedAttention<T>,
    queue: &T::Context,
) -> Result<Option<oi_kit_inference_nn::RetainedAttention<T>>, oi_kit_inference_nn::Error> {
    let Some(copies) = PUBLICATION_COPIES.get() else {
        return Ok(None);
    };
    let dense = read.materialize(queue)?;
    let (keys, values) = dense.operands();
    let copy = |value: &T| {
        let host = value.to_f32_vec(queue)?;
        T::from_f32_slice(&host, value.shape(), queue)?.cast_float(read.row().element, queue)
    };
    let keys = copy(keys)?;
    let values = copy(values)?;
    let read = oi_kit_inference_nn::RetainedAttention::from_dense_operands(
        dense.with_operands(keys, values),
        read.positions().end,
    )?;
    PUBLICATION_COPIES.set(Some(copies + 1));
    Ok(Some(read))
}

/// Checks each floating-point handoff in the dense reference against the host values
/// on the publishing device. Runs only inside the explicit reference scope.
pub(crate) fn verify_handoff<T: oi_kit_inference_nn::Tensor>(
    source: &T,
    placed: &T,
    from: &T::Context,
    to: &T::Context,
) -> Result<(), oi_kit_inference_nn::Error> {
    if PUBLICATION_COPIES.get().is_some() {
        let source = source.to_f32_vec(from)?;
        let placed = placed.to_f32_vec(to)?;
        if source.len() != placed.len()
            || !source
                .iter()
                .zip(placed)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        {
            return Err(oi_kit_inference_nn::Error::backend(
                "reference attention handoff changed a published value",
            ));
        }
    }
    Ok(())
}
