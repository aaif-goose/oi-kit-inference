//! Contracts of the optional batched row-selection mechanisms of `Tensor`.
//!
//! The probes are generic over the tensor so that a backend implementing
//! `topk_rows_within` or `checked_ascending_rows` runs them on its own
//! tensors. A mechanism that returns `None` requests the caller's portable
//! fallback; malformed operands must then still never yield a result.
use oi_kit_inference_nn::{AttentionMask, Error, Index, PadMode, Tensor};

/// Outcome of a mechanism whose failure may be reported when its results are read.
enum Settled<V> {
    Fallback,
    Values(V),
    Failed,
}

fn settle_topk<T: Tensor>(
    call: Result<Option<(T, T)>, Error>,
    context: &T::Context,
) -> Settled<(Vec<f32>, Vec<i32>)> {
    match call {
        Err(_) => Settled::Failed,
        Ok(None) => Settled::Fallback,
        Ok(Some((scores, rows))) => match (scores.to_f32_vec(context), rows.to_i32_vec(context)) {
            (Ok(scores), Ok(rows)) => Settled::Values((scores, rows)),
            _ => Settled::Failed,
        },
    }
}

fn settle_rows<T: Tensor>(
    call: Result<Option<T>, Error>,
    context: &T::Context,
) -> Settled<(Vec<i32>, Vec<i32>)> {
    match call {
        Err(_) => Settled::Failed,
        Ok(None) => Settled::Fallback,
        Ok(Some(rows)) => match rows.to_i32_vec(context) {
            Ok(values) => Settled::Values((rows.shape().to_vec(), values)),
            Err(_) => Settled::Failed,
        },
    }
}

fn f32s<T: Tensor>(values: &[f32], shape: &[i32], context: &T::Context) -> T {
    T::from_f32_slice(values, shape, context).unwrap()
}

fn i32s<T: Tensor>(values: &[i32], shape: &[i32], context: &T::Context) -> T {
    T::from_i32_slice(values, shape, context).unwrap()
}

/// Checks `Tensor::topk_rows_within`: the IEEE total order with ties to the
/// lower column, per-query lengths, column-ordered results with unused slots,
/// failure on every considered non-finite score, and rejection of malformed
/// operands.
pub(crate) fn topk_rows_within_conforms<T: Tensor>(context: &T::Context) {
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    // One payload table shared by five queries; column `c` carries `[10c, 10c + 1]`.
    let scores = f32s::<T>(
        &[
            1.0, 3.0, 3.0, -0.0, 0.0, 2.0, //
            0.0, -0.0, -0.0, 0.0, -1.0, nan, //
            5.0, 5.0, 5.0, 5.0, inf, -inf, //
            7.0, nan, nan, nan, nan, nan, //
            -2.0, -3.0, 9.0, 9.0, 9.0, 9.0,
        ],
        &[5, 6],
        context,
    );
    let shared: Vec<i32> = (0..6).flat_map(|c| [10 * c, 10 * c + 1]).collect();
    let shared = i32s::<T>(&shared, &[6, 2], context);
    let call = scores.topk_rows_within(&shared, &[6, 5, 4, 0, 2], 3, context);
    match settle_topk(call, context) {
        Settled::Values((kept, rows)) => {
            let expected_scores = [
                3.0, 3.0, 2.0, // columns 1, 2, 5
                0.0, -0.0, 0.0, // columns 0, 1, 3: +0 above -0, then the lower column
                5.0, 5.0, 5.0, // equal scores keep the lowest columns
                0.0, 0.0, 0.0, // nothing considered
                -2.0, -3.0, 0.0, // fewer considered columns than kept slots
            ];
            let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
            assert_eq!(bits(&kept), bits(&expected_scores), "kept scores");
            assert_eq!(
                rows,
                [
                    10, 11, 20, 21, 50, 51, //
                    0, 1, 10, 11, 30, 31, //
                    0, 1, 10, 11, 20, 21, //
                    -1, -1, -1, -1, -1, -1, //
                    0, 1, 10, 11, -1, -1,
                ],
                "kept rows"
            );
        }
        Settled::Fallback => {}
        Settled::Failed => {
            panic!("finite considered scores must select or request the fallback")
        }
    }

    // One payload table per query.
    let scores = f32s::<T>(&[1.0, 2.0, 3.0, 3.0, 2.0, 1.0], &[2, 3], context);
    let own = i32s::<T>(&[7, 8, 9, 4, 5, 6], &[2, 3, 1], context);
    match settle_topk(scores.topk_rows_within(&own, &[3, 3], 2, context), context) {
        Settled::Values((kept, rows)) => {
            assert_eq!(kept, [2.0, 3.0, 3.0, 2.0], "kept scores per query");
            assert_eq!(rows, [8, 9, 4, 5], "kept rows per query");
        }
        Settled::Fallback => {}
        Settled::Failed => panic!("per-query payloads must select or request the fallback"),
    }

    // Every considered non-finite score fails, including one ranked below the cutoff.
    let one = i32s::<T>(&[0, 1, 2], &[3, 1], context);
    for row in [
        [1.0, nan, 2.0],
        [5.0, 4.0, -inf],
        [inf, 1.0, 2.0],
        [5.0, 4.0, nan],
    ] {
        let scores = f32s::<T>(&row, &[1, 3], context);
        assert!(
            !matches!(
                settle_topk(scores.topk_rows_within(&one, &[3], 1, context), context),
                Settled::Values(_)
            ),
            "a considered score {row:?} must not be ranked"
        );
    }

    // Malformed operands fail or request the fallback; they never select.
    let scores = f32s::<T>(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3], context);
    let flat = f32s::<T>(&[1.0, 2.0, 3.0], &[3], context);
    let wrong_payload = f32s::<T>(&[0.0, 1.0, 2.0], &[3, 1], context);
    let short_payload = i32s::<T>(&[0, 1], &[2, 1], context);
    let wide = i32s::<T>(&[0, 1, 2, 3, 4, 5], &[3, 2], context);
    let malformed: [(&T, &T, &[i32], i32, &str); 9] = [
        (&flat, &one, &[3], 1, "rank-one scores"),
        (&scores, &wrong_payload, &[3, 3], 1, "F32 payload"),
        (
            &scores,
            &short_payload,
            &[3, 3],
            1,
            "payload of other columns",
        ),
        (&scores, &one, &[3], 1, "one length for two queries"),
        (&scores, &one, &[3, 4], 1, "length beyond the columns"),
        (&scores, &one, &[3, -1], 1, "negative length"),
        (&scores, &one, &[3, 3], 0, "no kept slot"),
        (&scores, &one, &[3, 3], -2, "negative count"),
        (
            &scores,
            &wide,
            &[3, 3],
            i32::MAX / 2 + 1,
            "result width beyond I32",
        ),
    ];
    for (scores, rows, lengths, count, case) in malformed {
        assert!(
            !matches!(
                settle_topk(
                    scores.topk_rows_within(rows, lengths, count, context),
                    context
                ),
                Settled::Values(_)
            ),
            "{case} must not select"
        );
    }
}

/// Checks `Tensor::checked_ascending_rows`: valid rows keep their values;
/// every violation of order, sign, upper bound or padding fails, possibly
/// when the result is read; malformed operands never yield a result.
pub(crate) fn checked_ascending_rows_conforms<T: Tensor>(context: &T::Context) {
    let valid = [1, 3, 5, -1, 0, -1, -1, -1, -1, -1, -1, -1, 2, 4, 6, 7];
    let rows = i32s::<T>(&valid, &[4, 4], context);
    match settle_rows(
        rows.checked_ascending_rows(&[3, 1, 0, 4], &[5, 0, 9, 7], context),
        context,
    ) {
        Settled::Values((shape, values)) => {
            assert_eq!(shape, [4, 4], "checked shape");
            assert_eq!(values, valid, "checked values");
        }
        Settled::Fallback => {}
        Settled::Failed => panic!("valid rows must be returned or request the host check"),
    }

    let violations: [(&[i32], &str); 6] = [
        (&[1, 1, -1], "a repeated value"),
        (&[2, 1, -1], "a decreasing value"),
        (&[-2, 1, -1], "a negative value"),
        (&[1, 6, -1], "a value above the upper bound"),
        (&[1, 2, 3], "a value after the bound"),
        (&[1, 2, -2], "padding other than -1"),
    ];
    for (row, case) in violations {
        let rows = i32s::<T>(row, &[1, 3], context);
        assert!(
            !matches!(
                settle_rows(rows.checked_ascending_rows(&[2], &[5], context), context),
                Settled::Values(_)
            ),
            "{case} must fail"
        );
    }

    let rows = i32s::<T>(&[1, 2, -1, 0, -1, -1], &[2, 3], context);
    let floating = f32s::<T>(&[1.0, 2.0, -1.0], &[1, 3], context);
    let flat = i32s::<T>(&[1, 2, -1], &[3], context);
    let malformed: [(&T, &[i32], &[i32], &str); 5] = [
        (&rows, &[2], &[5, 5], "one bound for two rows"),
        (&rows, &[2, 1], &[5], "one upper value for two rows"),
        (&rows, &[4, 1], &[5, 5], "a bound beyond the width"),
        (&floating, &[2], &[5], "F32 rows"),
        (&flat, &[2], &[5], "rank-one rows"),
    ];
    for (rows, bounds, upper, case) in malformed {
        assert!(
            !matches!(
                settle_rows(rows.checked_ascending_rows(bounds, upper, context), context),
                Settled::Values(_)
            ),
            "{case} must not be returned as checked"
        );
    }
}

/// A host tensor without the optional mechanisms: every probe sees `None`.
#[derive(Debug, Clone)]
struct PortableRows(Vec<i32>);

fn unsupported<T>() -> Result<T, Error> {
    Err(Error::backend("not exercised by the row-selection probes"))
}

impl Tensor for PortableRows {
    type Context = ();

    fn shape(&self) -> &[i32] {
        &self.0
    }
    fn unloaded_f32(shape: &[i32], _: &()) -> Result<Self, Error> {
        Ok(Self(shape.to_vec()))
    }
    fn from_f32_slice(_: &[f32], shape: &[i32], _: &()) -> Result<Self, Error> {
        Ok(Self(shape.to_vec()))
    }
    fn from_i32_slice(_: &[i32], shape: &[i32], _: &()) -> Result<Self, Error> {
        Ok(Self(shape.to_vec()))
    }
    fn compact(&self, _: &()) -> Result<Self, Error> {
        Ok(self.clone())
    }
    fn add(&self, _: &Self, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn subtract(&self, _: &Self, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn multiply(&self, _: &Self, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn multiply_scalar(&self, _: f32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn divide(&self, _: &Self, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn square(&self, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn maximum_scalar(&self, _: f32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn reshape(&self, _: &[i32], _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn transpose_axes(&self, _: &[i32], _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn swap_axes(&self, _: i32, _: i32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn transpose(&self, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn expand_dims(&self, _: i32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn squeeze_axes(&self, _: &[i32], _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn index(&self, _: &[Index], _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn take_axis(&self, _: &Self, _: i32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn concatenate(_: &[Self], _: i32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn stack(_: &[Self], _: i32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn matmul(_: &Self, _: &Self, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn sum_axis(_: &Self, _: i32, _: bool, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn argmin_axis(_: &Self, _: i32, _: bool, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn pad(_: &Self, _: &[(i32, i32)], _: PadMode, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn conv1d(_: &Self, _: &Self, _: i32, _: i32, _: i32, _: i32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn conv_transpose1d(
        _: &Self,
        _: &Self,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: i32,
        _: &(),
    ) -> Result<Self, Error> {
        unsupported()
    }
    fn linear(_: &Self, _: &Self, _: Option<&Self>, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn layer_norm(
        _: &Self,
        _: Option<&Self>,
        _: Option<&Self>,
        _: f32,
        _: oi_kit_inference_nn::LayerNormalizationArithmetic,
        _: &(),
    ) -> Result<Self, Error> {
        unsupported()
    }
    fn gelu(_: &Self, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn elu(_: &Self, _: f32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn rope(_: &Self, _: i32, _: bool, _: f32, _: f32, _: i32, _: &()) -> Result<Self, Error> {
        unsupported()
    }
    fn scaled_dot_product_attention(
        _: &Self,
        _: &Self,
        _: &Self,
        _: f32,
        _: AttentionMask<'_, Self>,
        _: &(),
    ) -> Result<Self, Error> {
        unsupported()
    }
}

#[test]
fn row_selection_mechanisms_may_request_the_portable_fallback() {
    topk_rows_within_conforms::<PortableRows>(&());
    checked_ascending_rows_conforms::<PortableRows>(&());
}
