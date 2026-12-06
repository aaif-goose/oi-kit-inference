use super::*;

fn stream() -> LiveCacheStream {
    LiveCacheStream {
        global_layer: 0,
        representation: CacheRepresentation::KeyValue,
        rank: None,
        protected_prefix: 0,
    }
}

fn append(manager: &Cache, cursor: &mut CacheStreamState<Tensor>, value: i32, width: usize) {
    let row = Tensor {
        shape: vec![1, 1, 1, width as i32],
        dtype: StoredDtype::I32,
        bytes: value.to_le_bytes().repeat(width).into(),
    };
    let page = CacheBlockArrays::KeyValue {
        keys: row.clone(),
        values: row,
    };
    manager
        .append_pages(&stream(), cursor, page, None, &())
        .unwrap();
}

fn values(manager: &Cache, cursor: &CacheStreamState<Tensor>) -> Vec<i32> {
    let ids = manager
        .layer_block_ids(0, stream().representation, 0, cursor.offset, 0)
        .unwrap();
    let mut result = Vec::new();
    let mut read = |pair: [&Tensor; 2]| {
        assert_eq!(pair[0].bytes, pair[1].bytes);
        for row in pair[0].bytes.chunks_exact(4 * pair[0].shape[3] as usize) {
            let value = i32::from_le_bytes(row[..4].try_into().unwrap());
            assert!(row.chunks_exact(4).all(|item| item == value.to_le_bytes()));
            result.push(value);
        }
    };
    for id in ids {
        read(manager.lease_block(&id, &()).unwrap().arrays().arrays());
    }
    if let Some([keys, values]) = &cursor.tail {
        read([keys, values]);
    }
    result
}

fn replay(options: &PagedCacheOptions, tokens: &[i32], width: usize) -> Vec<i32> {
    let manager = Cache::new(options.clone()).unwrap();
    let mut cursor = CacheStreamState::at_offset(0);
    for &token in tokens {
        append(&manager, &mut cursor, token, width);
    }
    values(&manager, &cursor)
}

#[test]
fn bounded_forks_copy_no_sealed_payload_and_reject_a_private_tail_atomically() {
    for pages in [4, 16, 64] {
        const WIDTH: usize = 8192;
        let tail = 8 * WIDTH as u64;
        let sealed = pages * 2 * tail;
        let options = PagedCacheOptions::new(2, sealed + 3 * tail, 0, 1).unwrap();
        let manager = Cache::new(options.clone()).unwrap();
        let pool = manager.pool().clone();
        let mut cursor = CacheStreamState::at_offset(0);
        let prefix: Vec<_> = (0..(2 * pages + 1) as i32).collect();
        for &value in &prefix {
            append(&manager, &mut cursor, value, WIDTH);
        }
        let estimate = manager.snapshot_estimate().unwrap();
        assert_eq!(estimate.retained_bytes - estimate.copy_bytes, sealed);
        let copies = COPY_BYTES.get();
        let first = manager.fork_session(&()).unwrap();
        let mut left = cursor
            .fork_cursor(|tensor| MemoryCacheBackend::copy_tensor(tensor, &()))
            .unwrap();
        let second = manager.fork_session(&()).unwrap();
        let mut right = cursor
            .fork_cursor(|tensor| MemoryCacheBackend::copy_tensor(tensor, &()))
            .unwrap();
        let report = pool.report().unwrap();
        assert_eq!(report.current_device_bytes, sealed + 3 * tail);
        assert!(matches!(
            manager.fork_session(&()),
            Err(CacheResidencyError::Pool(CachePoolError::BudgetExceeded {
                resource: CachePoolResource::Device,
                ..
            }))
        ));
        assert_eq!(pool.report().unwrap(), report);
        assert_eq!(COPY_BYTES.get() - copies, 2 * tail);
        println!("{pages} pages: {sealed} sealed bytes, 2 forks, 0 sealed bytes copied, {tail} private tail bytes per fork, {} catalog allowance per fork", estimate.copy_bytes);
        assert_eq!(values(&manager, &cursor), prefix);
        drop(manager);
        drop(cursor);
        append(&first, &mut left, 1000, WIDTH);
        assert_eq!(values(&second, &right), prefix);
        // Release the first continuation's private page; the second retains
        // the complete prefix while the first diverges inside a sealed page.
        first.truncate_stream(&stream(), &mut left, 1, &()).unwrap();
        append(&first, &mut left, 2000, WIDTH);
        assert_eq!(values(&first, &left), replay(&options, &[0, 2000], WIDTH));
        first.clear().unwrap();
        drop(first);
        append(&second, &mut right, -42, WIDTH);
        assert_eq!(
            values(&second, &right),
            replay(&options, &[prefix, vec![-42]].concat(), WIDTH)
        );
        drop(second);
        assert_eq!(pool.report().unwrap().current_device_bytes, 0);
    }
}

#[test]
fn tiered_fork_retains_exact_resident_resources_and_live_files_until_last_reader() {
    let directory = tempfile::tempdir().unwrap();
    let options = PagedCacheOptions::new(1, 16, 15, 1)
        .unwrap()
        .with_live_disk(directory.path(), 256, 1)
        .unwrap();
    let parent = Cache::new(options).unwrap();
    let pool = parent.pool().clone();
    let mut cursor = CacheStreamState::at_offset(0);
    for value in 0..6 {
        append(&parent, &mut cursor, value, 1);
    }
    // Drain already submitted writes so all three tiers are stable at the fork.
    let pending = parent.lock().unwrap().pending_spill().cloned();
    if let Some(ticket) = pending {
        parent.wait_for_host_release(&ticket).unwrap();
    }
    let before = pool.report().unwrap();
    assert!(before.current_host_bytes > 0 && before.current_disk_bytes > 0);
    let telemetry = parent.report().unwrap();
    let copies = COPY_BYTES.get();
    let child = parent.fork_session(&()).unwrap();
    {
        let source = parent.lock().unwrap();
        let branch = child.lock().unwrap();
        for ((_, a), (_, b)) in source.blocks.iter().zip(branch.blocks.iter()) {
            assert_eq!(a.tier(), b.tier());
            match a.tier() {
                CacheTier::Device => assert!(Arc::ptr_eq(
                    a.physical.device_resource().unwrap(),
                    b.physical.device_resource().unwrap()
                )),
                CacheTier::Host => assert!(Arc::ptr_eq(
                    &a.host_block().unwrap().buffers,
                    &b.host_block().unwrap().buffers
                )),
                CacheTier::Disk => assert!(Arc::ptr_eq(
                    a.physical.backing().unwrap(),
                    b.physical.backing().unwrap()
                )),
            }
        }
    }
    let after = pool.report().unwrap();
    assert_eq!(before.current_device_bytes, after.current_device_bytes);
    assert_eq!(before.current_host_bytes, after.current_host_bytes);
    assert_eq!(before.current_disk_bytes, after.current_disk_bytes);
    assert_eq!(copies, COPY_BYTES.get());
    let forked = parent.report().unwrap();
    assert_eq!(telemetry.demand_hits, forked.demand_hits);
    assert_eq!(telemetry.demand_misses, forked.demand_misses);
    assert_eq!(telemetry.transfer_bytes, forked.transfer_bytes);
    parent.clear().unwrap();
    drop(parent);
    assert_eq!(values(&child, &cursor), [0, 1, 2, 3, 4, 5]);
    assert!(child.report().unwrap().disk_promotions > 0);
    child.clear().unwrap();
    drop(child);
    let report = pool.report().unwrap();
    assert_eq!(
        (
            report.current_device_bytes,
            report.current_host_bytes,
            report.current_disk_bytes,
            report.current_transfer_in_flight_bytes
        ),
        (0, 0, 0, 0)
    );
    assert_eq!(directory.path().read_dir().unwrap().count(), 0);
}

#[test]
fn failed_packed_read_holds_admission_until_recovery() {
    let manager = Cache::new(PagedCacheOptions::new(4, 1024, 1024, 1).unwrap()).unwrap();
    let mut cursor = CacheStreamState::at_offset(0);
    for value in 0..5 {
        append(&manager, &mut cursor, value, 1);
    }
    let pool = manager.pool().clone();
    let baseline = pool.report().unwrap().current_device_bytes;
    let usage = oi_kit_inference_nn::AttentionRealizationUsage::default();
    FAIL_PACKED_READ.set(true);
    assert!(manager
        .realize_attention_range(&stream(), &cursor, 0..5, 8, &usage, &())
        .is_err());
    let retained = pool.report().unwrap().current_device_bytes - baseline;
    assert_eq!(retained, 40 + 32);
    assert_eq!(usage.live_bytes(), retained);
    drop(cursor);
    drop(manager);
    assert_eq!(
        pool.report().unwrap().current_device_bytes,
        baseline + retained
    );
    drop(HELD_READ.take().unwrap());
    assert_eq!(pool.report().unwrap().current_device_bytes, 0);
    assert_eq!(usage.live_bytes(), 0);
    println!("failed packed read retained {retained} workspace bytes and {baseline} source bytes until recovery");
}
