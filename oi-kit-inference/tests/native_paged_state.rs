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

fn private_copy<R>(expected_bytes: u64, fork: impl FnOnce() -> R) -> R {
    let (result, copies) = oi_kit_inference_core::cache::copy_profiling::measure(fork);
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
    let snapshot = private_copy(8, || state.isolated_snapshot(queue).unwrap());
    let prediction = private_copy(8, || state.fork_prediction_target_state(queue).unwrap());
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
        let fork = || private_copy(tail, || state.fork_prediction_target_state(queue).unwrap());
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
        println!("{pages} native pages, {sealed} sealed bytes, 0 sealed bytes copied, {tail} private bytes and {} catalog allowance per fork", metadata.copy_bytes);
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
    let mut candidate = private_copy(8, || kv.transaction_candidate(&queue).unwrap());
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
    let backbone = private_copy(8, || hybrid.transaction_candidate(&queue).unwrap());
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
        let branch = private_copy(16, || joint.branch().unwrap());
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
    let saved = private_copy(16, || joint.copy_isolated(&retention).unwrap());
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
    let mut saved = private_copy(8, || live.settled_prediction_fork(&queue).unwrap());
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
        let snapshot = private_copy(8, || state.isolated_snapshot(&queue).unwrap());
        let prediction = private_copy(if compressed { 8 } else { 4 }, || {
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
    state_owners::<MlxNeuralBackend, MlxCacheBackend>(queue.clone(), |queue| {
        queue.synchronize().unwrap()
    });
    hybrid_streams::<MlxNeuralBackend, MlxCacheBackend>(queue);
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
    let single = private_copy(8, || lanes[0].isolated_snapshot(&queue).unwrap());
    check_single(
        single.residency_manager().unwrap(),
        CacheRepresentation::CompressedLatentRotary,
    );
    drop(single);
    let other_lane = lanes.pop().unwrap();
    let subset = private_copy(8, || {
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
    let single = private_copy(8, || lanes[0].isolated_snapshot(&queue).unwrap());
    check_single(
        single.residency_manager().unwrap(),
        CacheRepresentation::KeyValue,
    );
    drop(single);
    let other_lane = lanes.pop().unwrap();
    let subset = private_copy(8, || {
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
