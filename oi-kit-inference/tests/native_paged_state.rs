//! Exercise the state owners installed by the replicated text and prediction bindings.
#![cfg(any(feature = "mlx", feature = "candle"))]
use oi_kit_inference_core::cache::mechanisms::{
    CacheCopySubmission, CacheTensorStorage, PoolingCacheStorage,
};
use oi_kit_inference_core::{
    cache::{
        append_stream::{
            AppendOnlyStream, AppendStreamBinding, AppendStreamLimits, AppendStreamSpec,
        },
        AppendStreamPolicy, CacheRankIdentity, CacheRepresentation, LayerCachePolicy,
        StateResidencyClass, StateTensorDimension, StateTensorDtype, StateTensorPolicy,
        StateTensorPresence, StateTensorRole,
    },
    scheduler::SemanticStateTransaction,
    AttentionPolicy, LayerSchedule,
};
use oi_kit_inference_nn::{
    AttentionCache, CompressedAttentionCache, CompressedAttentionState, NeuralBackend,
    PoolingAttentionCache, Tensor, TensorElementType,
};
use oi_kit_inference_runtime::{
    cache::live::CacheResidencyManager,
    state::{
        HybridCacheStorage, HybridState, KeyValueLayerState, KeyValueState, PoolingAttentionState,
        PortableTextState,
    },
    JointRealtimeState, PagedCacheOptions, RealtimeCopyLimits, StateLayout,
};
fn layout(policy: LayerCachePolicy) -> StateLayout {
    StateLayout::new(LayerSchedule::new(1, vec![policy]).unwrap()).unwrap()
}

fn keys<M: CacheTensorStorage>(range: std::ops::Range<i32>, queue: &M::Queue) -> M::Value {
    let values: Vec<_> = range.map(|token| token as f32).collect();
    M::Value::from_f32_slice(&values, &[1, 1, values.len() as i32, 1], queue).unwrap()
}

fn append<M: HybridCacheStorage>(
    state: &mut KeyValueState<M>,
    range: std::ops::Range<i32>,
    queue: &M::Queue,
) {
    let KeyValueLayerState::Paged(cache) = state.layer(0).unwrap() else {
        panic!("expected paged state")
    };
    let array = M::into_storage(keys::<M>(range, queue));
    cache.append(array.clone(), array, queue).unwrap();
}

fn manager<M: HybridCacheStorage>(state: &KeyValueState<M>) -> &CacheResidencyManager<M> {
    let KeyValueLayerState::Paged(cache) = &state.as_ref()[0] else {
        panic!("expected paged state")
    };
    cache.manager()
}

fn payloads<M: CacheTensorStorage>(
    manager: &CacheResidencyManager<M>,
    queue: &M::Queue,
) -> Vec<(usize, Vec<f32>)> {
    represented_payloads(manager, CacheRepresentation::KeyValue, queue)
}

fn represented_payloads<M: CacheTensorStorage>(
    manager: &CacheResidencyManager<M>,
    representation: CacheRepresentation,
    queue: &M::Queue,
) -> Vec<(usize, Vec<f32>)> {
    use oi_kit_inference_runtime::cache::live::CacheBlockArrays;
    let ids = manager
        .layer_block_ids(0, representation, 0, i64::MAX, 0)
        .unwrap();
    ids.iter()
        .map(|id| {
            let page = manager.lease_block(id, queue).unwrap();
            let keys = match page.arrays() {
                CacheBlockArrays::KeyValue { keys, .. } => keys,
                CacheBlockArrays::CompressedLatentRotary { latent, .. } => latent,
                CacheBlockArrays::AppendStream { records, .. } => records,
            };
            (
                std::ptr::from_ref(keys) as usize,
                M::borrow_value(keys).to_f32_vec(queue).unwrap(),
            )
        })
        .collect()
}

#[track_caller]
fn private_copy<R>(expected_bytes: u64, fork: impl FnOnce() -> R) -> R {
    let (result, traffic) = oi_kit_inference_core::cache::copy_profiling::measure_traffic(fork);
    assert!(
        traffic.packed.is_empty(),
        "unexpected native sequence packing {:?}",
        traffic.packed
    );
    let copies = traffic.copies;
    assert_eq!(
        copies.iter().sum::<u64>(),
        expected_bytes,
        "native copy requests {copies:?}"
    );
    result
}

fn check_branches<
    B: NeuralBackend<Tensor = M::Value>,
    M: CacheTensorStorage,
    S: PortableTextState<B, M>,
>(
    state: &S,
    manager: fn(&S) -> &CacheResidencyManager<M>,
    queue: &M::Queue,
) {
    let parent = manager(state);
    let sealed = payloads(parent, queue);
    assert_eq!(sealed.len(), 8);
    let before = parent.pool().report().unwrap();
    // A copy dropped before publication must still be visible to this measurement.
    let first = &parent
        .layer_block_ids(0, CacheRepresentation::KeyValue, 0, 2, 0)
        .unwrap()[0];
    let lease = parent.lease_block(first, queue).unwrap();
    let oi_kit_inference_runtime::cache::live::CacheBlockArrays::KeyValue { keys, .. } =
        lease.arrays()
    else {
        panic!("expected KV page")
    };
    private_copy(M::bytes(keys), || {
        drop(M::copy_tensor(keys, queue).unwrap())
    });
    drop(lease);
    // Forked attention shares immutable views. Each catalog still reserves
    // enough space to replace its private tail on a divergent append.
    let snapshot = private_copy(0, || state.isolated_snapshot(queue).unwrap());
    let prediction = private_copy(0, || state.fork_prediction_target_state(queue).unwrap());
    for child in [&snapshot, &prediction] {
        assert_ne!(manager(child).session_id(), parent.session_id());
        assert_eq!(manager(child).pool(), parent.pool());
        assert_eq!(payloads(manager(child), queue), sealed);
    }
    let report = parent.pool().report().unwrap();
    assert_eq!(
        report.current_device_bytes - before.current_device_bytes,
        16
    );
    assert_eq!(report.peak_device_bytes, report.current_device_bytes);
}

fn verify_native_fork_scaling<M: HybridCacheStorage>(queue: &M::Queue) {
    for pages in [4, 16, 64] {
        let tail = 8;
        let sealed = pages * 2 * tail;
        let options = PagedCacheOptions::new(2, sealed + 3 * tail, 0, 1)
            .unwrap()
            .with_full_attention(true);
        let catalog = CacheResidencyManager::<M>::new(options).unwrap();
        let pool = catalog.pool().clone();
        let layout = layout(LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap());
        let mut state = KeyValueState::paged(layout, catalog, None).unwrap();
        append(&mut state, 0..(2 * pages + 1) as i32, queue);
        let metadata = manager(&state).snapshot_estimate().unwrap();
        assert_eq!(metadata.retained_bytes - metadata.copy_bytes, sealed);
        let fork = || private_copy(0, || state.fork_prediction_target_state(queue).unwrap());
        let first = fork();
        let second = fork();
        assert_eq!(
            pool.report().unwrap().current_device_bytes,
            sealed + 3 * tail
        );
        assert!(state.fork_prediction_target_state(queue).is_err());
        assert_eq!(
            payloads(manager(&first), queue),
            payloads(manager(&second), queue)
        );
        drop((state, first, second));
        assert_eq!(pool.report().unwrap().current_device_bytes, 0);
        println!("{pages} native pages, {sealed} sealed bytes, 0 sealed bytes copied, {tail} reserved bytes and {} catalog allowance per fork", metadata.copy_bytes);
    }
}

/// Runs the resident masked-block operation against its explicitly joined
/// softmax domain and accounts for native sequence packing on each path.
fn resident_transient_attention<B, M>(length: i32, queue: &M::Queue)
where
    B: NeuralBackend<Tensor = M::Value>,
    M: HybridCacheStorage,
{
    use oi_kit_inference_core::cache::copy_profiling::measure_traffic;
    use oi_kit_inference_nn::{
        AttentionArithmetic, AttentionRequest, AttentionScanScratch, ReadOnlyCache,
    };
    use oi_kit_inference_runtime::cache::ResidentKeyValueCache;

    let mut cache = ResidentKeyValueCache::<M>::new_append_only();
    const WIDTH: usize = 64;
    let rows = |positions: std::ops::Range<i32>| {
        let n = positions.len() as i32;
        let values = positions
            .flat_map(|p| std::iter::repeat_n(p as f32, WIDTH))
            .collect::<Vec<_>>();
        M::Value::from_f32_slice(&values, &[1, 1, n, WIDTH as i32], queue).unwrap()
    };
    let prefix = rows(0..length);
    let (keys, values) = cache
        .update_for_attention(prefix.clone(), prefix, queue)
        .unwrap();
    let tail = rows(length..length + 1);
    let mut query = [0.; WIDTH];
    query[0] = 0.01;
    let queries = M::Value::from_f32_slice(&query, &[1, 1, 1, WIDTH as i32], queue).unwrap();
    let read = private_copy(0, || cache.retain_attention(&keys, &values, queue).unwrap());
    assert_eq!(read.positions(), 0..length);
    let retained = private_copy(0, || {
        read.attend::<B>(
            queries.clone(),
            1.0,
            AttentionArithmetic::Fused,
            None,
            queue,
        )
        .unwrap()
        .to_f32_vec(queue)
        .unwrap()
    });
    let reference = B::attention(
        queries.clone(),
        keys.clone(),
        values.clone(),
        1.0,
        None,
        queue,
    )
    .unwrap()
    .to_f32_vec(queue)
    .unwrap();
    assert!((retained[0] - reference[0]).abs() < 3e-5);
    let mask: Vec<_> = (0..=length)
        .map(|p| if p % 3 == 0 { -100.0 } else { 0.0 })
        .collect();
    let mask = M::Value::from_f32_slice(&mask, &[1, 1, 1, length + 1], queue).unwrap();
    let (actual, peak) = AttentionScanScratch::measure(|| {
        private_copy(0, || {
            let mut reader = ReadOnlyCache::new(&cache);
            let (keys, values) = reader
                .update_for_attention(tail.clone(), tail.clone(), queue)
                .unwrap();
            reader
                .attention(
                    AttentionRequest {
                        queries: queries.clone(),
                        keys,
                        values,
                        scale: 1.0,
                        arithmetic: AttentionArithmetic::Fused,
                        mask: Some(&mask),
                        sinks: None,
                        softcap: None,
                    },
                    queue,
                )
                .unwrap()
                .to_f32_vec(queue)
                .unwrap()
        })
    });
    // At least the retained weighted-value vector survives into the transient tile.
    assert!(peak.unwrap() >= size_of_val(&query) as u64);
    assert_eq!(cache.offset(), length);
    let (expected, traffic) = measure_traffic(|| {
        let join = |prefix| {
            M::into_value(
                M::concatenate_tokens(&[M::storage_ref(prefix), M::storage_ref(&tail)], 2, queue)
                    .unwrap(),
            )
        };
        B::attention(queries, join(&keys), join(&values), 1.0, Some(&mask), queue)
            .unwrap()
            .to_f32_vec(queue)
            .unwrap()
    });
    let packed = traffic.packed.iter().sum::<u64>();
    assert_eq!(packed, (length as u64 + 1) * 2 * size_of_val(&query) as u64);
    assert!(maximum_attention_error(&actual, &expected) < 3e-5);
    println!("resident transient attention at {length}: joined reference packs {packed} bytes, direct query packs and copies zero");
}

fn maximum_attention_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    assert!(!expected.is_empty());
    actual
        .iter()
        .zip(expected)
        .map(|(&a, &b)| {
            assert!(a.is_finite() && b.is_finite());
            (a - b).abs()
        })
        .fold(0., f32::max)
}

/// A query groups four query heads over two independently populated K/V heads.
fn grouped_attention<B, M>(length: i32, dtype: TensorElementType, queue: &M::Queue)
where
    B: NeuralBackend<Tensor = M::Value>,
    M: HybridCacheStorage,
{
    use oi_kit_inference_core::cache::copy_profiling::measure_traffic;
    use oi_kit_inference_nn::{
        AttentionArithmetic, AttentionRequest, AttentionScanScratch, ReadOnlyAttentionCache,
    };
    let tensor = |data: Vec<f32>, shape: &[i32]| {
        M::Value::from_f32_slice(&data, shape, queue)
            .unwrap()
            .cast_float(dtype, queue)
            .unwrap()
    };
    let data: Vec<_> = (0..2 * length * 4)
        .map(|p| ((p * 7 % 23) as f32 - 11.) / 13.)
        .collect();
    let strided = |values| {
        tensor(values, &[1, length, 2, 4])
            .transpose_axes(&[0, 2, 1, 3], queue)
            .unwrap()
    };
    let k = strided(data.clone());
    let v = strided(data.into_iter().rev().collect());
    // Rebuild the logical prefix in contiguous head-major storage for the reference.
    let reference_k = tensor(k.to_f32_vec(queue).unwrap(), &[1, 2, length, 4]);
    let reference_v = tensor(v.to_f32_vec(queue).unwrap(), &[1, 2, length, 4]);
    let q = tensor((0..16).map(|p| p as f32 / 10.).collect(), &[1, 4, 1, 4]);
    let dense = |keys, values, arithmetic, mask| {
        B::attention_with_sinks(
            AttentionRequest {
                queries: q.clone(),
                keys,
                values,
                arithmetic,
                scale: 0.5,
                mask,
                sinks: None,
                softcap: None,
            },
            queue,
        )
        .unwrap()
        .to_f32_vec(queue)
        .unwrap()
    };
    let options = PagedCacheOptions::new(4, 1 << 20, 1 << 20, 1)
        .unwrap()
        .with_full_attention(true);
    let policy = LayerCachePolicy::key_value(AttentionPolicy::Full, 2, 4).unwrap();
    let declared = StateLayout::new(LayerSchedule::new(3, vec![policy; 3]).unwrap())
        .unwrap()
        .with_refinement_attention_reads([1])
        .unwrap();
    // Global K/V slots 1 and 2 have identical geometry and different contents on this rank.
    let mut state = KeyValueState::<M>::paged(
        declared.slice(1..3).unwrap(),
        CacheResidencyManager::new(options).unwrap(),
        None,
    )
    .unwrap();
    state
        .layer(1)
        .unwrap()
        .update_for_attention(v.clone(), k.clone(), queue)
        .unwrap();
    let cache = state.layer(0).unwrap();
    let (page_k, page_v) = cache
        .update_for_attention(k.clone(), v.clone(), queue)
        .unwrap();
    // A model that keeps the temporary state or attempts an append cannot acquire target write authority.
    let escaped = oi_kit_inference_runtime::state::RuntimeState::<B>::with_committed_attention(
        &state,
        |projection| {
            assert!(matches!(
                projection.layer(1).unwrap(),
                KeyValueLayerState::Stateless
            ));
            assert_eq!(projection.layer(0).unwrap().offset(), length);
            let layer = projection.layer(0).unwrap();
            assert!(layer
                .update_for_attention(k.clone(), v.clone(), queue)
                .is_err());
            layer.clone()
        },
    )
    .unwrap();
    let transient = tensor(vec![0.; 8], &[1, 2, 1, 4]);
    assert!(escaped
        .attention_with_transient(
            oi_kit_inference_nn::AttentionRequest {
                queries: q.clone(),
                keys: transient.clone(),
                values: transient,
                scale: 0.5,
                arithmetic: AttentionArithmetic::Fused,
                mask: None,
                softcap: None,
                sinks: None
            },
            queue
        )
        .is_err());
    let cache = state.layer(0).unwrap();
    assert_eq!(cache.offset(), length);
    let mut resident =
        oi_kit_inference_runtime::cache::ResidentKeyValueCache::<M>::new_append_only();
    let (resident_k, resident_v) = resident
        .update_for_attention(k.clone(), v.clone(), queue)
        .unwrap();
    let retained = private_copy(0, || {
        resident
            .retain_attention(&resident_k, &resident_v, queue)
            .unwrap()
    });
    let paged = private_copy(0, || {
        cache.retain_attention(&page_k, &page_v, queue).unwrap()
    });
    let backing = |read: &oi_kit_inference_nn::RetainedAttention<M::Value>| {
        read.retained_bytes(|v| Some(M::bytes(M::storage_ref(v))))
            .unwrap()
    };
    let resident_bytes = backing(&retained);
    let paged_bytes = backing(&paged);
    let mut sliding = oi_kit_inference_runtime::cache::ResidentKeyValueCache::<M>::new_append_only_for_sliding_attention(length + 1);
    let (sliding_k, sliding_v) = sliding
        .update_for_attention(k.clone(), v.clone(), queue)
        .unwrap();
    let sliding_read = private_copy(0, || {
        sliding
            .retain_attention(&sliding_k, &sliding_v, queue)
            .unwrap()
    });
    let sliding_bytes = backing(&sliding_read);
    for (storage, read) in [
        ("paged", paged),
        ("resident", retained),
        ("strided", sliding_read),
    ] {
        for query_type in [
            TensorElementType::F32,
            TensorElementType::F16,
            TensorElementType::Bf16,
        ] {
            if query_type == dtype {
                continue;
            }
            let query = M::Value::from_f32_slice(
                &(0..16)
                    .map(|p| p as f32 * 0.10031 + 0.0015)
                    .collect::<Vec<_>>(),
                &[1, 4, 1, 4],
                queue,
            )
            .unwrap()
            .cast_float(query_type, queue)
            .unwrap();
            let dense = B::attention(
                query.cast_float(TensorElementType::F32, queue).unwrap(),
                reference_k
                    .cast_float(TensorElementType::F32, queue)
                    .unwrap(),
                reference_v
                    .cast_float(TensorElementType::F32, queue)
                    .unwrap(),
                0.5,
                None,
                queue,
            )
            .unwrap()
            .to_f32_vec(queue)
            .unwrap();
            let ((mixed, activity), peak) = AttentionScanScratch::measure(|| {
                measure_traffic(|| {
                    read.attend::<B>(query, 0.5, AttentionArithmetic::Fused, None, queue)
                        .unwrap()
                        .to_f32_vec(queue)
                        .unwrap()
                })
            });
            let err = maximum_attention_error(&mixed, &dense);
            assert!(err < 3e-5, "mixed {storage} attention error {err}");
            assert!(activity.copies.is_empty() && activity.packed.is_empty());
            if query_type != TensorElementType::F32 {
                assert!(peak.unwrap() >= 16 * size_of::<f32>() as u64);
            }
            println!("mixed {query_type:?}/{dtype:?} {storage} at {length}: max score error {err}, backing {}, submission scratch {peak:?}", backing(&read));
        }
        for arithmetic in [
            AttentionArithmetic::Fused,
            AttentionArithmetic::Float32,
            AttentionArithmetic::InputScores,
        ] {
            let (reference, baseline) = measure_traffic(|| {
                dense(reference_k.clone(), reference_v.clone(), arithmetic, None)
            });
            let (actual, peak) = AttentionScanScratch::measure(|| {
                private_copy(0, || {
                    read.attend::<B>(q.clone(), 0.5, arithmetic, None, queue)
                        .unwrap()
                        .to_f32_vec(queue)
                        .unwrap()
                })
            });
            let error = maximum_attention_error(&actual, &reference);
            assert!(
                error
                    < if dtype == TensorElementType::F32 {
                        3e-5
                    } else {
                        0.008
                    },
                "grouped {arithmetic:?} attention error {error}"
            );
            println!("{storage} {dtype:?} {arithmetic:?} retained at {length}: reference packing {} bytes, direct acquisition/consumption 0/0, backing {}, submission scratch {peak:?}, maximum error {error}", baseline.packed.iter().sum::<u64>(), backing(&read));
        }
    }
    let tail = tensor(vec![0.4; 8], &[1, 2, 1, 4]);
    let mask = tensor(
        (0..4 * (length + 1))
            .map(|i| if i % 3 == 1 { -100. } else { 0. })
            .collect(),
        &[1, 4, 1, length + 1],
    );
    let join = |prefix| {
        M::into_value(
            M::concatenate_tokens(&[M::storage_ref(prefix), M::storage_ref(&tail)], 2, queue)
                .unwrap(),
        )
    };
    for arithmetic in [
        AttentionArithmetic::Fused,
        AttentionArithmetic::Float32,
        AttentionArithmetic::InputScores,
    ] {
        let expected = dense(
            join(&reference_k),
            join(&reference_v),
            arithmetic,
            Some(&mask),
        );
        let request = || oi_kit_inference_nn::AttentionRequest {
            queries: q.clone(),
            keys: tail.clone(),
            values: tail.clone(),
            scale: 0.5,
            arithmetic,
            mask: Some(&mask),
            sinks: None,
            softcap: None,
        };
        for (name, bytes) in [
            ("resident", resident_bytes),
            ("strided", sliding_bytes),
            ("paged", paged_bytes),
        ] {
            let ((output, activity), peak) = AttentionScanScratch::measure(|| {
                measure_traffic(|| {
                    let output = match name {
                        "resident" => resident.attention_with_transient(request(), queue),
                        "strided" => sliding.attention_with_transient(request(), queue),
                        _ => cache.attention_with_transient(request(), queue),
                    };
                    output.unwrap().to_f32_vec(queue).unwrap()
                })
            });
            assert!(activity.copies.is_empty() && activity.packed.is_empty());
            let largest = activity.conversions.iter().copied().max().unwrap_or(0);
            assert!(
                largest <= 32 * 2 * 4 * 4,
                "unbounded K/V conversion: {largest}"
            );
            if dtype == TensorElementType::F16 {
                assert!(largest > 0);
                println!("{name} F16 at {length}: largest K/V conversion {largest} bytes; {} read completions",activity.read_completions);
            }
            if name == "resident" {
                assert!(activity.read_completions <= 1);
            }
            let error = maximum_attention_error(&output, &expected);
            assert!(
                error
                    < if dtype != TensorElementType::F32 {
                        0.008
                    } else {
                        3e-5
                    },
                "masked grouped transient error {error}"
            );
            assert!(peak.is_some_and(|bytes| bytes > 0));
            println!("{name} {dtype:?} {arithmetic:?} transient at {length}: direct copy/pack 0/0, backing {bytes}, submission scratch {peak:?}, maximum error {error}");
        }
    }
}

/// A dense alias to an unsealed tail retains its original pool membership through its last consumer.
fn tail_only_admission<M: HybridCacheStorage>(queue: &M::Queue) {
    use oi_kit_inference_nn::RetainedAttention;
    let options = PagedCacheOptions::new(128, 1 << 20, 1 << 20, 1).unwrap();
    let manager = CacheResidencyManager::<M>::new(options).unwrap();
    let pool = manager.pool().clone();
    let mut state = KeyValueState::paged(
        layout(LayerCachePolicy::key_value(AttentionPolicy::sliding(3).unwrap(), 1, 64).unwrap()),
        manager,
        None,
    )
    .unwrap();
    let data: Vec<_> = (0..127).flat_map(|p| [p as f32; 64]).collect();
    let prefix = M::Value::from_f32_slice(&data, &[1, 1, 127, 64], queue).unwrap();
    let cache = state.layer(0).unwrap();
    let (k, v) = cache
        .update_for_attention(prefix.clone(), prefix, queue)
        .unwrap();
    let read = cache.retain_attention(&k, &v, queue).unwrap();
    let dense = private_copy(0, || read.materialize(queue).unwrap());
    assert_eq!(dense.realized_result_bytes(), 0);
    let alias = RetainedAttention::from_dense_operands(dense, 127).unwrap();
    assert_eq!(read.positions(), 124..127);
    let backing_bytes = 127 * 64 * 2 * 4;
    assert_eq!(
        alias.retained_bytes(|t| Some(M::bytes(M::storage_ref(t)))),
        Some(backing_bytes)
    );
    drop((read, k, v, state));
    assert_eq!(pool.report().unwrap().current_device_bytes, backing_bytes);
    let source = alias.transfer_pool().unwrap();
    assert!(source
        .reserve_copy(pool.limits().device_bytes(), 0, 1)
        .is_err());
    let copy = source.reserve_copy(12, 12, 12).unwrap();
    assert_eq!(
        pool.report().unwrap().current_device_bytes,
        backing_bytes + 12
    );
    assert_eq!(pool.report().unwrap().current_host_bytes, 12);
    assert_eq!(pool.report().unwrap().current_transfer_in_flight_bytes, 12);
    drop(copy);
    assert_eq!(pool.report().unwrap().current_host_bytes, 0);
    assert_eq!(pool.report().unwrap().current_transfer_in_flight_bytes, 0);
    let dense = alias.materialize(queue).unwrap();
    drop(alias);
    assert_eq!(
        dense.operands().0.to_f32_vec(queue).unwrap(),
        data[124 * 64..]
    );
    assert_eq!(pool.report().unwrap().current_device_bytes, backing_bytes);
    drop(dense);
    assert_eq!(pool.report().unwrap().current_device_bytes, 0);
    println!("tail-only alias: {backing_bytes} retained bytes after publisher teardown, 12 source + 12 host bytes during copy, 0 at last release");
}

/// Compares the retained operation with materialized keys from the same
/// publisher. Each subsequent append or replacement occurs before the query.
fn retained_attention<B, M>(queue: &M::Queue)
where
    B: NeuralBackend<Tensor = M::Value>,
    M: HybridCacheStorage,
{
    tail_only_admission::<M>(queue);
    for length in [9, 33, 129] {
        for dtype in [
            TensorElementType::F32,
            TensorElementType::Bf16,
            TensorElementType::F16,
        ] {
            grouped_attention::<B, M>(length, dtype, queue);
        }
        resident_transient_attention::<B, M>(length, queue);
        for window in [None, Some(5)] {
            let options = PagedCacheOptions::new(4, 1 << 20, 1 << 20, 1)
                .unwrap()
                .with_full_attention(true);
            let manager = CacheResidencyManager::<M>::new(options).unwrap();
            let pool = manager.pool().clone();
            let policy = window.map_or(AttentionPolicy::Full, |w| {
                AttentionPolicy::sliding(w).unwrap()
            });
            let mut state = KeyValueState::paged(
                layout(LayerCachePolicy::key_value(policy, 1, 1).unwrap()),
                manager,
                None,
            )
            .unwrap();
            let inputs = keys::<M>(0..length, queue);
            let cache = state.layer(0).unwrap();
            let (k, v) = cache
                .update_for_attention(inputs.clone(), inputs, queue)
                .unwrap();
            let before = pool.report().unwrap().current_device_bytes;
            let read = private_copy(0, || cache.retain_attention(&k, &v, queue).unwrap());
            let extra = pool.report().unwrap().current_device_bytes - before;
            let start = window.map_or(0, |w| (length - w as i32).max(0));
            assert_eq!(read.positions(), start..length);
            // Reuse every absolute address with deliberately different contents.
            state.clear().unwrap();
            append(&mut state, 1000..1000 + length, queue);
            let query = M::Value::from_f32_slice(&[0.01], &[1, 1, 1, 1], queue).unwrap();
            let actual = private_copy(0, || {
                read.attend::<B>(
                    query.clone(),
                    1.,
                    oi_kit_inference_nn::AttentionArithmetic::Fused,
                    None,
                    queue,
                )
                .unwrap()
                .to_f32_vec(queue)
                .unwrap()
            });
            let live_before = pool.report().unwrap().current_device_bytes;
            let (dense, traffic) =
                oi_kit_inference_core::cache::copy_profiling::measure_traffic(|| {
                    read.materialize(queue).unwrap()
                });
            let (dense_keys, dense_values) = dense.operands();
            let reference_bytes: u64 = traffic.copies.iter().sum();
            let visible = (length - start) as u64;
            assert_eq!(traffic.packed.iter().sum::<u64>(), visible * 8);
            // Each sealed slice is compacted before release; the partial tail aliases.
            assert_eq!(reference_bytes, (visible - 1) * 8);
            assert_eq!(
                dense.realization_peak_bytes(),
                reference_bytes + visible * 8
            );
            assert_eq!(
                pool.report().unwrap().current_device_bytes - live_before,
                visible * 8
            );
            let explicit = keys::<M>(start..length, queue);
            assert_eq!(
                dense_keys.to_f32_vec(queue).unwrap(),
                explicit.to_f32_vec(queue).unwrap()
            );
            assert_eq!(
                dense_values.to_f32_vec(queue).unwrap(),
                explicit.to_f32_vec(queue).unwrap()
            );
            let expected = B::attention(query, explicit.clone(), explicit, 1., None, queue)
                .unwrap()
                .to_f32_vec(queue)
                .unwrap();
            assert!(
                (actual[0] - expected[0]).abs() < 3e-5,
                "retained {actual:?}, materialized {expected:?}"
            );
            let scratch = read.peak_scan_scratch_bytes().unwrap();
            println!("peak block scratch {scratch}; attention frontier {length}, visible {}, additional admitted device bytes {extra}, acquisition and consumption native cache copies 0; materialized reference compacted {reference_bytes} bytes and packed {} bytes",length-start, visible * 8);
            drop((dense, read, state));
            assert_eq!(pool.report().unwrap().current_device_bytes, 0);
        }
    }
}

/// A query keeps its original host and disk pages after the publisher is
/// destroyed. An explicit dense realization must obtain its own working space.
fn tiered_attention<B, M>(queue: &M::Queue)
where
    B: NeuralBackend<Tensor = M::Value>,
    M: HybridCacheStorage,
{
    use oi_kit_inference_runtime::cache::{CachePoolLimits, CachePoolUsage, CacheResidencyPool};
    let directory = tempfile::tempdir().unwrap();
    let host = 4 * M::host_capacity_bound(16).unwrap();
    let pool = CacheResidencyPool::new(
        CachePoolLimits::new(1 << 20, host * 8, host * 8, 1 << 20).unwrap(),
    );
    let options = PagedCacheOptions::new(4, 80, host, 1)
        .unwrap()
        .with_live_disk(directory.path(), 1 << 20, 1)
        .unwrap()
        .with_full_attention(true)
        .with_pool(pool.clone())
        .unwrap();
    let mut state = KeyValueState::<M>::paged(
        layout(LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap()),
        CacheResidencyManager::new(options).unwrap(),
        None,
    )
    .unwrap();
    for start in (0..32).step_by(4) {
        append(&mut state, start..start + 4, queue);
    }
    let tail = keys::<M>(32..33, queue);
    let cache = state.layer(0).unwrap();
    let (keys, values) = cache
        .update_for_attention(tail.clone(), tail, queue)
        .unwrap();
    let read = cache.retain_attention(&keys, &values, queue).unwrap();
    let report = manager(&state).report().unwrap();
    assert!(report.current_disk_bytes > 0 && report.current_host_bytes > 0);
    drop(state);
    let occupied = pool.report().unwrap().current_device_bytes;
    let deny = pool
        .reserve(CachePoolUsage {
            device_bytes: pool.limits().device_bytes() - occupied - 264,
            ..Default::default()
        })
        .unwrap();
    assert!(
        read.materialize(queue).is_err(),
        "packed operands fit but compacted page staging exceeds admission"
    );
    drop(deny);
    assert_eq!(pool.report().unwrap().current_device_bytes, occupied);
    let query = M::Value::from_f32_slice(&[0.01], &[1, 1, 1, 1], queue).unwrap();
    let actual = read
        .attend::<B>(
            query.clone(),
            1.,
            oi_kit_inference_nn::AttentionArithmetic::Fused,
            None,
            queue,
        )
        .unwrap();
    let explicit = self::keys::<M>(0..33, queue);
    let expected = B::attention(query, explicit.clone(), explicit, 1., None, queue).unwrap();
    assert!(
        (actual.to_f32_vec(queue).unwrap()[0] - expected.to_f32_vec(queue).unwrap()[0]).abs()
            < 3e-5
    );
    println!("retained tiered query after publisher teardown: {} host bytes, {} disk bytes at acquisition", report.current_host_bytes, report.current_disk_bytes);
    drop(read);
    let final_usage = pool.report().unwrap();
    assert_eq!(
        (
            final_usage.current_device_bytes,
            final_usage.current_host_bytes,
            final_usage.current_disk_bytes,
            final_usage.current_transfer_in_flight_bytes
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(directory.path().read_dir().unwrap().count(), 0);
}

/// A retained scan and a dense realization must see the same encoded history
/// across partial appends, a crossing-page rollback and publisher teardown.
fn encoded_history<B, M>(queue: &M::Queue, dtype: TensorElementType)
where
    B: NeuralBackend<Tensor = M::Value>,
    M: HybridCacheStorage,
{
    use oi_kit_inference_core::{KvCompression, KvEncoding::*};
    let arithmetic = if dtype == TensorElementType::Bf16 {
        oi_kit_inference_nn::AttentionArithmetic::InputScores
    } else {
        oi_kit_inference_nn::AttentionArithmetic::Fused
    };
    for compression in [
        KvCompression {
            keys: Hadamard4,
            values: Hadamard3,
        },
        KvCompression {
            keys: AffineInt8,
            values: Hadamard3,
        },
        KvCompression::uniform(AffineInt8),
        KvCompression::uniform(AffineInt4),
        KvCompression {
            keys: TurboQuant3,
            values: TurboQuant4,
        },
        KvCompression {
            keys: TurboQuantProd4,
            values: TurboQuant3,
        },
        KvCompression {
            keys: Dense,
            values: AffineInt4,
        },
    ] {
        let defer = compression.keys == Hadamard4;
        let spill = compression.keys == AffineInt4;
        let directory = tempfile::tempdir().unwrap();
        let host = 4 * M::host_capacity_bound(4 * 2 * 44).unwrap();
        let pool = oi_kit_inference_runtime::cache::CacheResidencyPool::new(
            oi_kit_inference_runtime::cache::CachePoolLimits::new(
                1 << 20,
                host * 8,
                1 << 20,
                1 << 20,
            )
            .unwrap(),
        );
        // Resident decode crosses a complete batch, a partial batch and a
        // tail. Odd page lengths exercise partial SIMD reductions.
        let options = if spill {
            PagedCacheOptions::new(4, 2048, host, 1)
                .unwrap()
                .with_live_disk(directory.path(), 1 << 20, 1)
                .unwrap()
        } else {
            PagedCacheOptions::new(37, 1 << 20, 0, 1).unwrap()
        };
        let options = options
            .with_pool(pool.clone())
            .unwrap()
            .with_full_attention(true)
            .with_kv_compression(compression)
            .with_kv_compression_schedule(if defer {
                oi_kit_inference_core::KvCompressionSchedule::AfterPrefill
            } else {
                Default::default()
            });
        let manager = CacheResidencyManager::<M>::new(options).unwrap();

        let mut state = KeyValueState::<M>::paged(
            layout(LayerCachePolicy::key_value(AttentionPolicy::Full, 2, 64).unwrap()),
            manager,
            None,
        )
        .unwrap();
        let tensor = |start: i32, len: i32| {
            let data: Vec<_> = (start * 128..(start + len) * 128)
                .map(|i| (i as f32 * 0.13).sin())
                .collect();
            let tensor = M::Value::from_f32_slice(&data, &[1, len, 2, 64], queue)
                .unwrap()
                .transpose_axes(&[0, 2, 1, 3], queue)
                .unwrap();
            if dtype != TensorElementType::F32 {
                tensor.cast_float(dtype, queue).unwrap()
            } else {
                tensor
            }
        };
        let cache = state.layer(0).unwrap();
        let total = if spill { 10 } else { 373 };
        for (start, len) in [(0, 3), (3, total - 3)] {
            cache
                .update_for_attention(tensor(start, len), tensor(start + 2, len), queue)
                .unwrap();
        }

        let KeyValueLayerState::Paged(cache) = cache else {
            panic!("expected paged KV")
        };
        if defer {
            assert_eq!(cache.tail_len(), total);
        } else {
            assert!(cache.report().unwrap().current_device_bytes < total as u64 * 128 * 2 * 4);
        }
        let prefix = if spill {
            cache
                .append(
                    M::into_storage(tensor(10, 23)),
                    M::into_storage(tensor(12, 23)),
                    queue,
                )
                .unwrap();
            assert!(cache.report().unwrap().current_disk_bytes > 0);
            30
        } else {
            337
        };
        if !spill && compression.keys == AffineInt8 && compression.values == Hadamard3 {
            // A truncated page must remain self-describing after the original
            // cursor is gone. Opening an existing catalog must also preserve
            // enough geometry to read before the next append.
            cache.truncate(prefix - 2, queue).unwrap();
            let probe = |cache: &oi_kit_inference_runtime::cache::PagedKeyValueCache<M>| {
                let read = cache
                    .read_transient(
                        oi_kit_inference_nn::AttentionRequest {
                            queries: tensor(1, 1),
                            keys: tensor(2, 1),
                            values: tensor(3, 1),
                            arithmetic,
                            scale: 0.125,
                            mask: None,
                            sinks: None,
                            softcap: None,
                        },
                        queue,
                    )
                    .unwrap();
                M::borrow_value(&read).to_f32_vec(queue).unwrap()
            };
            let expected = probe(cache);
            *cache = oi_kit_inference_runtime::cache::PagedKeyValueCache::new(
                cache.manager().clone(),
                0,
                None,
            )
            .unwrap();
            assert_eq!(probe(cache), expected);
            let saved = cache.checkpoint_clone_state().unwrap();
            cache
                .append(
                    M::into_storage(tensor(99, 1)),
                    M::into_storage(tensor(80, 1)),
                    queue,
                )
                .unwrap();
            cache
                .append(
                    M::into_storage(tensor(100, 1)),
                    M::into_storage(tensor(81, 1)),
                    queue,
                )
                .unwrap();
            let branch_expected = probe(cache);
            let held = pool
                .reserve(oi_kit_inference_runtime::cache::CachePoolUsage {
                    device_bytes: (1 << 20) - pool.report().unwrap().current_device_bytes,
                    ..Default::default()
                })
                .unwrap();
            assert!(state.isolated_snapshot(queue).is_err());
            drop(held);
            let mut branch = state.isolated_snapshot(queue).unwrap();
            let KeyValueLayerState::Paged(cache) = state.layer(0).unwrap() else {
                unreachable!()
            };
            cache.restore_checkpoint(&saved, queue).unwrap();
            assert_eq!(probe(cache), expected);
            let KeyValueLayerState::Paged(child) = branch.layer(0).unwrap() else {
                unreachable!()
            };
            assert_eq!(probe(child), branch_expected);
            child
                .append(
                    M::into_storage(tensor(101, 1)),
                    M::into_storage(tensor(82, 1)),
                    queue,
                )
                .unwrap();
            assert_eq!(probe(cache), expected);
            child.finalize().unwrap();
            let reopened = oi_kit_inference_runtime::cache::PagedKeyValueCache::new(
                child.manager().clone(),
                0,
                None,
            )
            .unwrap();
            assert_eq!(probe(&reopened), probe(child));
        }
        let KeyValueLayerState::Paged(cache) = state.layer(0).unwrap() else {
            unreachable!()
        };
        if !spill {
            // Replay a tentative suffix after rollback with a partially filled page.
            for _ in 0..2 {
                cache.truncate(prefix - 2, queue).unwrap();
                for i in (prefix as i32 - 2)..prefix as i32 {
                    cache
                        .append(
                            M::into_storage(tensor(i, 1)),
                            M::into_storage(tensor(i + 2, 1)),
                            queue,
                        )
                        .unwrap();
                }
            }
        } else {
            cache.truncate(prefix, queue).unwrap();
        }
        let cache = state.layer(0).unwrap();
        let (k, v) = cache
            .update_for_attention(
                tensor(prefix as i32, 1),
                tensor(prefix as i32 + 2, 1),
                queue,
            )
            .unwrap();
        let query = tensor(2, 1);
        let request = |keys, values| oi_kit_inference_nn::AttentionRequest {
            queries: query.clone(),
            keys,
            values,
            arithmetic,
            scale: 0.125,
            mask: None,
            sinks: None,
            softcap: None,
        };
        let live = cache
            .attention(request(k.clone(), v.clone()), queue)
            .unwrap()
            .to_f32_vec(queue)
            .unwrap();
        let read = cache.retain_attention(&k, &v, queue).unwrap();
        drop(state);
        let dense = read.materialize(queue).unwrap();
        let (keys, values) = dense.operands();
        let expected =
            B::attention_with_sinks(request(keys.clone(), values.clone()), queue).unwrap();
        let reference = expected.to_f32_vec(queue).unwrap();
        let live_error = maximum_attention_error(&live, &reference);
        assert!(
            live_error < 1e-4,
            "live {compression:?} {dtype:?} error {live_error}"
        );
        let actual = read
            .attend::<B>(query, 0.125, arithmetic, None, queue)
            .unwrap();
        let retained_error =
            maximum_attention_error(&actual.to_f32_vec(queue).unwrap(), &reference);
        assert!(
            retained_error < 1e-4,
            "retained {compression:?} {dtype:?} error {retained_error}"
        );
    }
}

#[cfg(feature = "candle")]
#[test]
fn candle_encoded_history() {
    use oi_kit_inference_backend_candle::{CandleCacheStorage, CandleContext, CandleNeuralBackend};
    encoded_history::<CandleNeuralBackend, CandleCacheStorage>(
        &CandleContext::cpu(),
        TensorElementType::F32,
    );
}

#[cfg(feature = "mlx")]
#[test]
fn mlx_encoded_history() {
    use oi_kit_inference_backend_mlx::backend::{
        nn::shared::MlxNeuralBackend, runtime::cache::MlxCacheBackend,
    };
    let queue =
        safemlx::Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
    encoded_history::<MlxNeuralBackend, MlxCacheBackend>(&queue, TensorElementType::F32);
}

#[cfg(all(feature = "mlx", feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal"]
fn mlx_metal_encoded_history() {
    use oi_kit_inference_backend_mlx::backend::{
        nn::shared::MlxNeuralBackend, runtime::cache::MlxCacheBackend,
    };
    let queue =
        safemlx::Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Gpu, 0));
    for dtype in [
        TensorElementType::F32,
        TensorElementType::F16,
        TensorElementType::Bf16,
    ] {
        encoded_history::<MlxNeuralBackend, MlxCacheBackend>(&queue, dtype);
    }
}

#[cfg(all(feature = "candle-metal", target_os = "macos"))]
#[test]
#[ignore = "requires Metal"]
fn candle_metal_encoded_history() {
    use oi_kit_inference_backend_candle::{CandleCacheStorage, CandleContext, CandleNeuralBackend};
    let plan = oi_kit_inference_core::DevicePlan::new("candle", "metal:0").unwrap();
    let queue = CandleContext::open(&plan).unwrap();
    for dtype in [
        TensorElementType::F32,
        TensorElementType::F16,
        TensorElementType::Bf16,
    ] {
        encoded_history::<CandleNeuralBackend, CandleCacheStorage>(&queue, dtype);
    }
}

fn state_owners<B, M>(queue: M::Queue, synchronize: impl Fn(&M::Queue))
where
    B: NeuralBackend<Tensor = M::Value> + 'static,
    M: HybridCacheStorage + CacheCopySubmission + PoolingCacheStorage,
{
    // 8 two-token pages (128 bytes) and private tails. A full second
    // prefix cannot fit. A rank-local placement uses this same owner.
    let options = PagedCacheOptions::new(2, 200, 0, 1)
        .unwrap()
        .with_full_attention(true);
    retained_attention::<B, M>(&queue);
    tiered_attention::<B, M>(&queue);
    verify_native_fork_scaling::<M>(&queue);
    verify_atomic_truncation::<B, M>(&queue);
    let kv_layout = layout(LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap());
    let mut kv = KeyValueState::<M>::paged(
        kv_layout.clone(),
        CacheResidencyManager::<M>::new(options.clone()).unwrap(),
        Some(CacheRankIdentity::new(Some(0), Some(1), None)),
    )
    .unwrap();
    append(&mut kv, 0..17, &queue);
    check_branches::<B, M, _>(&kv, manager, &queue);
    let mut candidate = private_copy(0, || kv.transaction_candidate(&queue).unwrap());
    let sealed = payloads(manager(&kv), &queue);
    assert_eq!(payloads(manager(&candidate), &queue), sealed);
    let mut abandoned = private_copy(8, || kv.branch().unwrap());
    abandoned.clear().unwrap();
    drop(abandoned);
    assert_eq!(payloads(manager(&kv), &queue), sealed);
    let mut rejected = kv.branch().unwrap();
    append(&mut rejected, 17..18, &queue);
    KeyValueState::<M>::discard_branch(rejected).unwrap();
    assert_eq!(payloads(manager(&kv), &queue), sealed);
    let mut accepted = kv.branch().unwrap();
    append(&mut accepted, 17..18, &queue);
    let stale = kv.branch().unwrap();
    kv.commit_branch(accepted).unwrap();
    assert!(kv.commit_branch(stale).is_err());
    drop(kv);
    append(&mut candidate, 99..100, &queue);
    assert_eq!(
        payloads(manager(&candidate), &queue).last().unwrap().1,
        [16., 99.]
    );

    let mut hybrid = HybridState::paged(
        kv_layout,
        CacheResidencyManager::<M>::new(options.clone()).unwrap(),
        None,
        &[],
    )
    .unwrap();
    let prefix = keys::<M>(0..17, &queue);
    hybrid
        .layer(0)
        .unwrap()
        .update_for_attention(prefix.clone(), prefix, &queue)
        .unwrap();
    check_branches::<B, M, _>(&hybrid, |state| state.residency_manager().unwrap(), &queue);
    let backbone = private_copy(0, || hybrid.transaction_candidate(&queue).unwrap());
    assert_eq!(
        payloads(backbone.residency_manager().unwrap(), &queue),
        payloads(hybrid.residency_manager().unwrap(), &queue)
    );

    append(&mut candidate, 18..19, &queue);
    let mut joint = JointRealtimeState::new(
        backbone,
        candidate,
        queue.clone(),
        RealtimeCopyLimits {
            max_branch_bytes: 8 << 20,
            max_total_copy_bytes: 64 << 20,
        },
    )
    .unwrap();
    let (left, right) = joint.parts();
    let left_pool = left.residency_manager().unwrap().pool().clone();
    let right_pool = manager(right).pool().clone();
    let expected_left = payloads(left.residency_manager().unwrap(), &queue);
    let expected_right = payloads(manager(right), &queue);
    let baseline = left_pool.report().unwrap().current_device_bytes;
    let free = 200 - right_pool.report().unwrap().current_device_bytes;
    let reservation = right_pool
        .reserve(oi_kit_inference_runtime::CachePoolUsage {
            device_bytes: free,
            ..Default::default()
        })
        .unwrap();
    assert!(matches!(
        joint.branch(),
        Err(oi_kit_inference_runtime::JointStateError::Speech(_))
    ));
    assert!(joint.copy_bytes_consumed() > 0);
    drop(reservation);
    // The failed second copy leaves the first owner with the submission until retirement.
    synchronize(&queue);
    M::reclaim_copies();
    assert_eq!(left_pool.report().unwrap().current_device_bytes, baseline);
    for commit in [false, true] {
        let branch = private_copy(0, || joint.branch().unwrap());
        let (left, right) = branch.parts();
        assert_eq!(
            payloads(left.residency_manager().unwrap(), &queue),
            expected_left
        );
        assert_eq!(payloads(manager(right), &queue), expected_right);
        if commit {
            joint.commit_branch(branch).unwrap();
        } else {
            JointRealtimeState::discard_branch(branch).unwrap();
        }
    }

    use oi_kit_inference_core::execution_control::{SnapshotLimits, SnapshotResourceKind};
    use oi_kit_inference_runtime::execution_control::{IsolatedStateCopy, SnapshotBudget};
    let estimate = joint.estimate_isolated_copy().unwrap();
    assert!(estimate.retained_bytes > estimate.copy_bytes);
    let budget = SnapshotBudget::new(SnapshotLimits {
        max_snapshots: 1,
        max_branches: 1,
        retained_bytes: 8 << 20,
        cumulative_copy_bytes: 8 << 20,
    });
    let retention = budget
        .reserve(SnapshotResourceKind::Snapshot, Some(estimate))
        .unwrap();
    let saved = private_copy(0, || joint.copy_isolated(&retention).unwrap());
    joint.restore_isolated(saved).unwrap();
    assert_eq!(payloads(manager(joint.parts().1), &queue), expected_right);

    // Independent autoregressive proposal seeds and their restores use this
    // erased boundary. Advancing beyond the window must preserve the seed.
    use oi_kit_inference_runtime::{
        executable_binding::text_invocation::TextPredictionLane,
        speculative::PortablePredictionTargetState,
    };
    let sliding_kv =
        layout(LayerCachePolicy::key_value(AttentionPolicy::sliding(6).unwrap(), 1, 1).unwrap());
    let mut source = KeyValueState::<M>::paged(
        sliding_kv,
        CacheResidencyManager::<M>::new(options.clone()).unwrap(),
        None,
    )
    .unwrap();
    append(&mut source, 0..5, &queue);
    let initial = payloads(manager(&source), &queue);
    let mut live =
        PortablePredictionTargetState::<B, M, oi_kit_inference_core::BackendFailure>::from_state(
            source,
        );
    let mut saved = private_copy(0, || live.settled_prediction_fork(&queue).unwrap());
    let mut restored: KeyValueState<M> = saved
        .settled_prediction_fork(&queue)
        .unwrap()
        .take_state()
        .unwrap();
    let mut live: KeyValueState<M> = live.take_state().unwrap();
    assert_ne!(manager(&live).session_id(), manager(&restored).session_id());
    append(&mut restored, 5..13, &queue);
    restored.clear().unwrap();
    live.clear().unwrap();
    let mut saved: KeyValueState<M> = saved.take_state().unwrap();
    assert_eq!(payloads(manager(&saved), &queue), initial);
    append(&mut saved, 5..6, &queue);
    assert_eq!(
        payloads(manager(&saved), &queue).last().unwrap().1,
        [4., 5.]
    );

    let sliding =
        layout(LayerCachePolicy::key_only(AttentionPolicy::sliding(18).unwrap(), 1, 1).unwrap());
    let mut pooling = PoolingAttentionState::<B, M>::paged(
        sliding,
        CacheResidencyManager::<M>::new(options).unwrap(),
        0,
        0,
        None,
    )
    .unwrap();
    let local_keys = |range: std::ops::Range<i32>| {
        let values: Vec<_> = range.map(|v| v as f32).collect();
        M::Value::from_f32_slice(&values, &[1, values.len() as i32, 1], &queue).unwrap()
    };
    pooling.as_mut()[0]
        .append_local(local_keys(0..17), &queue)
        .unwrap();
    check_branches::<B, M, _>(
        &pooling,
        |state| state.as_ref()[0].residency_manager().unwrap(),
        &queue,
    );
    let before = payloads(pooling.as_ref()[0].residency_manager().unwrap(), &queue);
    let checkpoint = pooling.checkpoint_clone_state().unwrap();
    pooling.as_mut()[0]
        .append_local(local_keys(17..25), &queue)
        .unwrap();
    pooling.restore_checkpoint(&checkpoint, &queue).unwrap();
    assert_eq!(
        payloads(pooling.as_ref()[0].residency_manager().unwrap(), &queue),
        before
    );
    let continued = pooling.as_mut()[0]
        .append_local(local_keys(17..18), &queue)
        .unwrap();
    assert_eq!(
        continued.to_f32_vec(&queue).unwrap(),
        (0..18).map(|id| id as f32).collect::<Vec<_>>()
    );
}

fn verify_atomic_truncation<B: NeuralBackend<Tensor = M::Value>, M: HybridCacheStorage>(
    queue: &M::Queue,
) {
    fn verify<
        B: NeuralBackend<Tensor = M::Value>,
        M: HybridCacheStorage,
        S: PortableTextState<B, M>,
    >(
        mut state: S,
        manager: CacheResidencyManager<M>,
        queue: &M::Queue,
    ) {
        let sibling = state.isolated_snapshot(queue).unwrap();
        let pages = |layer| {
            manager
                .layer_block_ids(layer, CacheRepresentation::KeyValue, 0, 5, 0)
                .unwrap()
        };
        let original = [pages(0), pages(1)];
        let occupancy = manager.pool().report().unwrap().current_device_bytes;
        let lease = manager.lease_block(&original[1][1], queue).unwrap();
        assert!(state.retain_causal_prefix(3, queue).is_err());
        assert_eq!(state.layer_positions(), [5, 5]);
        assert_eq!([pages(0), pages(1)], original);
        assert_eq!(
            manager.pool().report().unwrap().current_device_bytes,
            occupancy
        );
        drop(lease);
        assert!(state.retain_causal_prefix(3, queue).unwrap());
        assert_eq!(state.layer_positions(), [3, 3]);
        assert_eq!(sibling.layer_positions(), [5, 5]);
        for (layer, prior) in original.iter().enumerate() {
            let ids = pages(layer);
            assert_eq!(ids.len(), 2);
            assert_eq!(ids[0], prior[0]);
            assert_eq!((ids[1].start, ids[1].end), (2, 3));
            let lease = manager.lease_block(&ids[1], queue).unwrap();
            let oi_kit_inference_runtime::cache::live::CacheBlockArrays::KeyValue { keys, values } =
                lease.arrays()
            else {
                panic!("expected KV page")
            };
            for tensor in [keys, values] {
                assert_eq!(M::borrow_value(tensor).to_f32_vec(queue).unwrap(), [2.]);
            }
        }
    }
    let policy = LayerCachePolicy::key_value(AttentionPolicy::Full, 1, 1).unwrap();
    let layout =
        StateLayout::new(LayerSchedule::new(2, vec![policy.clone(), policy]).unwrap()).unwrap();
    let options = PagedCacheOptions::new(2, 200, 0, 1)
        .unwrap()
        .with_full_attention(true);
    let mgr = CacheResidencyManager::<M>::new(options.clone()).unwrap();
    let mut kv = KeyValueState::paged(layout.clone(), mgr.clone(), None).unwrap();
    let other = CacheResidencyManager::<M>::new(options).unwrap();
    let mut hybrid = HybridState::paged(layout, other.clone(), None, &[]).unwrap();
    for layer in 0..2 {
        let prefix = keys::<M>(0..5, queue);
        let KeyValueLayerState::Paged(cache) = kv.layer(layer).unwrap() else {
            panic!("expected paged KV")
        };
        cache
            .append(
                M::into_storage(prefix.clone()),
                M::into_storage(prefix.clone()),
                queue,
            )
            .unwrap();
        hybrid
            .layer(layer)
            .unwrap()
            .update_for_attention(prefix.clone(), prefix, queue)
            .unwrap();
    }
    verify::<B, M, _>(kv, mgr, queue);
    verify::<B, M, _>(hybrid, other, queue);
}

fn hybrid_streams<B: NeuralBackend<Tensor = M::Value>, M: HybridCacheStorage>(queue: M::Queue) {
    let options = PagedCacheOptions::new(2, 256, 0, 1)
        .unwrap()
        .with_full_attention(true);
    let limits = AppendStreamLimits {
        entries: 32,
        page_entries: 2,
        read_entries: 32,
    };
    let spec = AppendStreamSpec {
        slot: 0,
        width: 1,
        element: TensorElementType::F32,
    };
    let binding = AppendStreamBinding {
        layer: 0,
        lanes: 1,
        limits,
        scratch_bytes: limits.scratch_bytes(&spec).unwrap(),
        payload_bytes: 128,
        catalog_bytes: 8192,
        spec,
    };
    for compressed in [true, false] {
        let (policy, bindings, representation) = if compressed {
            (
                LayerCachePolicy::compressed_latent_rotary(AttentionPolicy::Full, 1, 1).unwrap(),
                &[][..],
                CacheRepresentation::CompressedLatentRotary,
            )
        } else {
            let append = AppendStreamPolicy::new(0, 1, StateTensorDtype::Float32, 1).unwrap();
            (
                LayerCachePolicy::key_value_with_state(
                    AttentionPolicy::Full,
                    1,
                    1,
                    vec![StateTensorPolicy {
                        role: StateTensorRole::Convolution { slot: 0 },
                        shape: vec![StateTensorDimension::fixed(1).unwrap()],
                        dtype: StateTensorDtype::Float32,
                        residency: StateResidencyClass::AlwaysDeviceMutable,
                        presence: StateTensorPresence::Optional,
                    }],
                    vec![append],
                )
                .unwrap(),
                std::slice::from_ref(&binding),
                CacheRepresentation::AppendStream { slot: 0, lane: 0 },
            )
        };
        let mut state = HybridState::paged(
            layout(policy),
            CacheResidencyManager::<M>::new(options.clone()).unwrap(),
            None,
            bindings,
        )
        .unwrap();
        let values = (0..17).map(|id| id as f32).collect::<Vec<_>>();
        let layer = state.layer(0).unwrap();
        if compressed {
            let latent = M::Value::from_f32_slice(&values, &[1, 17, 1], &queue).unwrap();
            layer
                .append(
                    CompressedAttentionState {
                        latent: latent.clone(),
                        rotary: latent,
                    },
                    &queue,
                )
                .unwrap();
        } else {
            *layer
                .fixed_component(StateTensorRole::Convolution { slot: 0 })
                .unwrap() = Some(M::Value::from_f32_slice(&[42.], &[1], &queue).unwrap());
            let rows = M::Value::from_f32_slice(&values, &[17, 1], &queue).unwrap();
            layer
                .append_stream(0, 0)
                .unwrap()
                .append(0, rows, &queue)
                .unwrap();
        }
        let source =
            represented_payloads(state.residency_manager().unwrap(), representation, &queue);
        assert_eq!(source.len(), 8);
        let snapshot = private_copy(0, || state.isolated_snapshot(&queue).unwrap());
        let prediction = private_copy(0, || {
            oi_kit_inference_runtime::DecoderPipelineState::<B>::fork_pipeline_state(&state, &queue)
                .unwrap()
        });
        if !compressed {
            *state
                .layer(0)
                .unwrap()
                .fixed_component(StateTensorRole::Convolution { slot: 0 })
                .unwrap() = None;
        }
        drop(state);
        for mut child in [snapshot, prediction] {
            if !compressed {
                let fixed = child
                    .layer(0)
                    .unwrap()
                    .fixed_component(StateTensorRole::Convolution { slot: 0 })
                    .unwrap()
                    .as_ref()
                    .unwrap();
                assert_eq!(fixed.to_f32_vec(&queue).unwrap(), [42.]);
            }
            assert_eq!(
                represented_payloads(child.residency_manager().unwrap(), representation, &queue),
                source
            );
        }
    }
}

#[cfg(feature = "mlx")]
#[test]
#[cfg_attr(feature = "metal", ignore = "requires accessible Metal initialization")]
fn mlx_paged_state_ownership() {
    use oi_kit_inference_backend_mlx::backend::{
        nn::shared::MlxNeuralBackend, runtime::cache::MlxCacheBackend,
    };
    let queue =
        safemlx::Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
    // Keep an unevaluated consumer graph on a second stream across teardown
    // and reuse of every target address. The graph must own the first read.
    let other =
        safemlx::Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Cpu, 0));
    let mut publisher =
        oi_kit_inference_runtime::cache::ResidentKeyValueCache::<MlxCacheBackend>::new_append_only(
        );
    let prefix = keys::<MlxCacheBackend>(0..9, &queue);
    let (k, v) = publisher
        .update_for_attention(prefix.clone(), prefix, &queue)
        .unwrap();
    let ready = safemlx::transforms::async_eval_with_event([k.as_ref(), v.as_ref()]).unwrap();
    ready.wait_on(&other).unwrap();
    let read = publisher.retain_attention(&k, &v, &queue).unwrap();
    // A zero query gives the mean over the original nine positions.
    let query = keys::<MlxCacheBackend>(0..1, &other);
    let output = read
        .attend::<MlxNeuralBackend>(
            query,
            1.,
            oi_kit_inference_nn::AttentionArithmetic::Fused,
            None,
            &other,
        )
        .unwrap();
    let done = safemlx::transforms::async_eval_with_event([output.as_ref()]).unwrap();
    // A distinct graph is intentionally evaluated only after all publisher handles are gone.
    let lazy = read
        .attend::<MlxNeuralBackend>(
            keys::<MlxCacheBackend>(1..2, &other),
            1.,
            oi_kit_inference_nn::AttentionArithmetic::Fused,
            None,
            &other,
        )
        .unwrap();
    drop((read, k, v, ready));
    publisher.clear();
    let replacement = keys::<MlxCacheBackend>(100..109, &queue);
    let (k, v) = publisher
        .update_for_attention(replacement.clone(), replacement, &queue)
        .unwrap();
    safemlx::transforms::async_eval_with_event([k.as_ref(), v.as_ref()])
        .unwrap()
        .synchronize()
        .unwrap();
    drop((publisher, k, v));
    done.synchronize().unwrap();
    assert!((output.to_f32_vec(&other).unwrap()[0] - 4.0).abs() < 1e-5);
    let weights: Vec<_> = (0..9).map(|p| (p as f32 - 8.).exp()).collect();
    let expected = weights
        .iter()
        .enumerate()
        .map(|(p, w)| p as f32 * w)
        .sum::<f32>()
        / weights.iter().sum::<f32>();
    assert!((lazy.to_f32_vec(&other).unwrap()[0] - expected).abs() < 1e-5);
    state_owners::<MlxNeuralBackend, MlxCacheBackend>(queue.clone(), |queue| {
        queue.synchronize().unwrap()
    });
    hybrid_streams::<MlxNeuralBackend, MlxCacheBackend>(queue);
}

#[cfg(all(feature = "mlx", feature = "metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal adapter"]
fn mlx_metal_reads_grouped_attention() {
    use oi_kit_inference_backend_mlx::backend::{
        nn::shared::MlxNeuralBackend, runtime::cache::MlxCacheBackend,
    };
    let queue =
        safemlx::Stream::new_with_device(&safemlx::Device::new(safemlx::DeviceType::Gpu, 0));
    for length in [9, 33, 129] {
        for dtype in [
            TensorElementType::F32,
            TensorElementType::Bf16,
            TensorElementType::F16,
        ] {
            grouped_attention::<MlxNeuralBackend, MlxCacheBackend>(length, dtype, &queue);
        }
    }
}

#[cfg(all(feature = "candle-metal", target_os = "macos"))]
#[test]
#[ignore = "requires a Metal adapter"]
fn candle_metal_reads_grouped_attention() {
    use oi_kit_inference_backend_candle::{CandleCacheStorage, CandleContext, CandleNeuralBackend};
    let device = oi_kit_inference_core::DevicePlan::new("candle", "metal:0").unwrap();
    let queue = CandleContext::open(&device).unwrap();
    // Keep an actual retained-tail submission open while a separate Metal FIFO
    // completes its read. The first FIFO performs a single completion at finish.
    use oi_kit_inference_backend_candle::CandleTensor;
    use oi_kit_inference_core::cache::{
        copy_profiling::measure_traffic,
        mechanisms::{
            BlockAttentionStorage, CacheAttentionAccumulator, CacheAttentionInput,
            PagedAttentionGeometry, PagedAttentionOperands,
        },
    };
    let q = CandleTensor::from_f32_slice(&[0.], &[1, 1, 1, 1], &queue).unwrap();
    let kv = CandleTensor::from_f32_slice(&[1., 3.], &[1, 1, 2, 1], &queue).unwrap();
    let mut scan = CandleCacheStorage::read_only_block_attention(
        PagedAttentionOperands {
            queries: &q,
            scale: 1.,
            mask: None,
            sinks: None,
            softcap: None,
            arithmetic: oi_kit_inference_nn::AttentionArithmetic::Fused,
        },
        PagedAttentionGeometry {
            query_start: 1,
            context_end: 2,
            window: None,
            prefix: 0,
            transient_context_start: None,
        },
        &queue,
    )
    .unwrap();
    let (_, submitted) = measure_traffic(|| {
        scan.accumulate(
            CacheAttentionInput::RetainedTail,
            0..2,
            [&kv, &kv],
            &queue,
            (),
        )
        .unwrap()
    });
    assert_eq!(submitted.read_completions, 0);
    std::thread::spawn(move || {
        let other = CandleContext::open(&device).unwrap();
        let q = CandleTensor::from_f32_slice(&[0.], &[1, 1, 1, 1], &other).unwrap();
        let v = CandleTensor::from_f32_slice(&[2., 4.], &[1, 1, 2, 1], &other).unwrap();
        let read = oi_kit_inference_nn::RetainedAttention::from_tensors(v.clone(), v, 2).unwrap();
        let (output, activity) = measure_traffic(|| {
            read.attend::<CandleNeuralBackend>(
                q,
                1.,
                oi_kit_inference_nn::AttentionArithmetic::Fused,
                None,
                &other,
            )
            .unwrap()
            .to_f32_vec(&other)
            .unwrap()
        });
        assert_eq!(output, [3.]);
        assert_eq!(activity.read_completions, 1);
    })
    .join()
    .unwrap();
    let (output, finished) =
        measure_traffic(|| scan.finish(&queue).unwrap().to_f32_vec(&queue).unwrap());
    assert_eq!(output, [2.]);
    assert_eq!(finished.read_completions, 1);
    println!("independent Metal FIFO completed while retained read open; source submit/finish markers 0/1");
    for length in [9, 33, 129] {
        for dtype in [
            TensorElementType::F32,
            TensorElementType::Bf16,
            TensorElementType::F16,
        ] {
            grouped_attention::<CandleNeuralBackend, CandleCacheStorage>(length, dtype, &queue);
        }
    }
}

#[cfg(feature = "candle")]
#[test]
fn candle_paged_state_ownership() {
    use oi_kit_inference_backend_candle::{CandleCacheStorage, CandleContext, CandleNeuralBackend};
    let queue = CandleContext::cpu();
    state_owners::<CandleNeuralBackend, CandleCacheStorage>(queue.clone(), |_| {});
    hybrid_streams::<CandleNeuralBackend, CandleCacheStorage>(queue);
}

#[cfg(feature = "candle")]
#[test]
fn prediction_lane_lists_fork_their_common_catalog_once() {
    use oi_kit_inference_backend_candle::{
        CandleCacheStorage, CandleContext, CandleNeuralBackend, CandleTensor,
    };
    use oi_kit_inference_core::checkpoint_mechanisms::TextBindingResources;
    use oi_kit_inference_runtime::{
        cache::CompressedLatentCache,
        speculative::{
            PoolingPredictionStateProfile, PredictionStateLifecycle,
            SequentialPredictionStateProfile,
        },
        state::PoolingAttentionLayer,
    };
    type Materializer = <CandleContext as TextBindingResources>::PredictionMaterializer;
    type Sequential = SequentialPredictionStateProfile;
    type Pooling = PoolingPredictionStateProfile;
    let queue = CandleContext::cpu();
    let options = PagedCacheOptions::new(2, 200, 0, 1)
        .unwrap()
        .with_full_attention(true);
    let parent = CacheResidencyManager::<CandleCacheStorage>::new(options).unwrap();
    let mut lanes = Vec::new();
    for layer in 0..2 {
        let mut lane = CompressedLatentCache::new_paged(parent.clone(), layer, None).unwrap();
        let latent =
            CandleTensor::from_f32_slice(&[0., 1., 2., 3., 4.], &[1, 5, 1], &queue).unwrap();
        lane.append(
            CompressedAttentionState {
                latent: latent.clone(),
                rotary: latent,
            },
            &queue,
        )
        .unwrap();
        lanes.push(lane);
    }
    // Two 40-byte lanes leave room for exactly one private 8-byte tail.
    let reserve = || {
        parent
            .pool()
            .reserve(oi_kit_inference_runtime::CachePoolUsage {
                device_bytes: 200 - parent.pool().report().unwrap().current_device_bytes - 8,
                ..Default::default()
            })
            .unwrap()
    };
    let reservation = reserve();
    let check_single = |child: &CacheResidencyManager<CandleCacheStorage>, repr| {
        assert_eq!(parent.pool().report().unwrap().current_device_bytes, 200);
        assert_eq!(
            represented_payloads(&parent, repr, &queue),
            represented_payloads(child, repr, &queue)
        );
        assert!(child.layer_block_ids(1, repr, 0, 5, 0).unwrap().is_empty());
    };
    let single = private_copy(0, || lanes[0].isolated_snapshot(&queue).unwrap());
    check_single(
        single.residency_manager().unwrap(),
        CacheRepresentation::CompressedLatentRotary,
    );
    drop(single);
    let other_lane = lanes.pop().unwrap();
    let subset = private_copy(0, || {
        <Sequential as PredictionStateLifecycle<CandleNeuralBackend, Materializer>>::snapshot(
            &lanes, &queue,
        )
        .unwrap()
        .unwrap()
    });
    check_single(
        subset[0].residency_manager().unwrap(),
        CacheRepresentation::CompressedLatentRotary,
    );
    let estimate = <Sequential as PredictionStateLifecycle<CandleNeuralBackend,Materializer>>::snapshot_estimate(&lanes).unwrap();
    assert_eq!(estimate.retained_bytes - estimate.copy_bytes, 32);
    drop(subset);
    lanes.push(other_lane);
    drop(reservation);
    let estimate = <Sequential as PredictionStateLifecycle<CandleNeuralBackend,Materializer>>::snapshot_estimate(&lanes).unwrap();
    assert_eq!(estimate.retained_bytes - estimate.copy_bytes, 64);
    let copied =
        <Sequential as PredictionStateLifecycle<CandleNeuralBackend, Materializer>>::snapshot(
            &lanes, &queue,
        )
        .unwrap()
        .unwrap();
    let child = copied[0].residency_manager().unwrap();
    assert_eq!(
        copied[1].residency_manager().unwrap().session_id(),
        child.session_id()
    );
    assert_eq!(parent.pool().report().unwrap().managers, 2);
    assert_eq!(
        represented_payloads(&parent, CacheRepresentation::CompressedLatentRotary, &queue),
        represented_payloads(child, CacheRepresentation::CompressedLatentRotary, &queue)
    );
    drop(copied);
    drop(lanes);
    parent.clear().unwrap();
    let mut lanes = Vec::new();
    for layer in 0..2 {
        let mut lane = PoolingAttentionLayer::Local(
            KeyValueLayerState::paged(parent.clone(), layer, Some(8), true, None).unwrap(),
        );
        let keys = CandleTensor::from_f32_slice(&[0., 1., 2., 3., 4.], &[1, 5, 1], &queue).unwrap();
        lane.append_local(keys, &queue).unwrap();
        lanes.push(lane);
    }
    let reservation = reserve();
    let single = private_copy(0, || lanes[0].isolated_snapshot(&queue).unwrap());
    check_single(
        single.residency_manager().unwrap(),
        CacheRepresentation::KeyValue,
    );
    drop(single);
    let other_lane = lanes.pop().unwrap();
    let subset = private_copy(0, || {
        <Pooling as PredictionStateLifecycle<CandleNeuralBackend, Materializer>>::snapshot(
            &lanes, &queue,
        )
        .unwrap()
        .unwrap()
    });
    check_single(
        subset[0].residency_manager().unwrap(),
        CacheRepresentation::KeyValue,
    );
    drop(subset);
    lanes.push(other_lane);
    drop(reservation);
    let copied =
        <Pooling as PredictionStateLifecycle<CandleNeuralBackend, Materializer>>::snapshot(
            &lanes, &queue,
        )
        .unwrap()
        .unwrap();
    let child = copied[0].residency_manager().unwrap();
    assert_eq!(
        copied[1].residency_manager().unwrap().session_id(),
        child.session_id()
    );
    assert_eq!(parent.pool().report().unwrap().managers, 2);
    assert_eq!(payloads(&parent, &queue), payloads(child, &queue));
}
