//! Host and device memory observations for ROCm contexts.
//!
//! The allocator is `saferocm`'s per-device size-class cache, shared by
//! every context on one ordinal. Its counters map to the neutral facts as
//! the `saferocm` README describes: active allocations are the active,
//! retiring and quarantined bytes, the cache is the cached bytes, device
//! allocations are the bytes reserved from HIP, and pinned host memory is
//! the staging pool (in use and cached) plus quarantined pinned bytes.
//!
//! The cache is bounded: a device starts with `saferocm`'s default policy
//! (a quarter of the smaller of its total memory and the memory free when
//! the process first opened it), which is reported as the native default
//! until anything sets a policy on the device, and as explicit after that.

use oi_kit_inference_core::{
    capability::{
        DeviceMemoryCapacity, ExecutionMemoryPlacement, NativeMemoryFacts, ParameterMemoryFacts,
    },
    AllocatorCachePolicyReport, AllocatorCachePolicySource, AllocatorObservation,
    AllocatorTelemetry, AvailableMemory, ObservationKind, Observed, PhysicalMemorySemantics,
};

use crate::RocmContext;

fn bytes(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

fn counter(value: usize, source: &str) -> Observed<u64> {
    Observed::Available {
        value: bytes(value),
        kind: ObservationKind::Observational,
        source: source.into(),
    }
}

impl RocmContext {
    /// Whether the device shares physical memory with the host.
    pub fn physical_semantics(&self) -> PhysicalMemorySemantics {
        if self.device().info().integrated {
            PhysicalMemorySemantics::Unified
        } else {
            PhysicalMemorySemantics::SeparateTiers
        }
    }

    /// Allocator counters of this context's device, shared by every context
    /// on it.
    pub fn memory_facts(&self) -> NativeMemoryFacts {
        let stats = self.device().memory_stats();
        let unavailable = stats
            .active_bytes
            .saturating_add(stats.retiring_bytes)
            .saturating_add(stats.quarantined_bytes);
        NativeMemoryFacts {
            active_allocation_bytes: counter(
                unavailable,
                "saferocm active, retiring and quarantined device bytes",
            ),
            allocator_cache_bytes: counter(stats.cached_bytes, "saferocm size-class cache"),
            device_allocated_bytes: counter(
                stats.reserved_bytes,
                "saferocm bytes reserved from HIP",
            ),
            pinned_host_bytes: counter(
                stats
                    .staging_in_use_bytes
                    .saturating_add(stats.staging_cached_bytes)
                    .saturating_add(stats.quarantined_host_bytes),
                "saferocm staging pool and quarantined pinned bytes",
            ),
            physical_semantics: self.physical_semantics(),
        }
    }

    /// Host memory and, for a discrete card, the device's capacity and the
    /// bytes this process could still allocate on it: HIP's free memory plus
    /// this process's reusable cache.
    pub fn available_memory(&self) -> AvailableMemory {
        let semantics = self.physical_semantics();
        let mut memory = oi_kit_inference_core::host_memory::observe(semantics);
        if semantics == PhysicalMemorySemantics::SeparateTiers {
            let device = self.device();
            let cached = device.memory_stats().cached_bytes;
            memory.device = Some(DeviceMemoryCapacity {
                total_bytes: Observed::exact(
                    bytes(device.info().total_memory),
                    "HIP device properties total global memory",
                ),
                available_bytes: device.memory_info().map_or_else(
                    |error| Observed::unavailable(error.to_string()),
                    |info| Observed::Available {
                        value: bytes(info.free.saturating_add(cached)),
                        kind: ObservationKind::Observational,
                        source: "hipMemGetInfo free memory plus this process's saferocm cache"
                            .into(),
                    },
                ),
            });
        }
        memory
    }

    /// The allocator cache bound of the device's current policy.
    pub fn allocator_cache_limit(&self) -> Observed<u64> {
        let device = self.device();
        let default = device.allocator_policy_is_default();
        match device.cache_limit() {
            Some(limit) => Observed::exact(
                bytes(limit),
                if default {
                    "saferocm default allocator cache limit (a quarter of the smaller of total and free device memory when first opened)"
                } else {
                    "saferocm allocator cache limit set on the device"
                },
            ),
            None => Observed::unsupported("the saferocm allocator cache limit was removed"),
        }
    }

    /// The allocator cache policy, unless its limit was removed.
    pub fn cache_policy(&self) -> Option<AllocatorCachePolicyReport> {
        let device = self.device();
        let source = if device.allocator_policy_is_default() {
            AllocatorCachePolicySource::NativeDefault
        } else {
            AllocatorCachePolicySource::Explicit
        };
        device
            .cache_limit()
            .map(|limit| AllocatorCachePolicyReport {
                limit_bytes: bytes(limit),
                source,
            })
    }

    /// Placement, allocator counters and capacity for parameter memory
    /// reports. Every context on one card shares the allocator.
    pub fn parameter_memory(&self) -> ParameterMemoryFacts {
        let ordinal = self.placement().ordinal();
        ParameterMemoryFacts {
            placement: ExecutionMemoryPlacement {
                device: self.placement().device_plan(),
                host_execution: false,
                allocator: Some(format!("rocm:gpu:{ordinal}")),
            },
            native: self.memory_facts(),
            available: self.available_memory(),
            allocator_cache_limit: self.allocator_cache_limit(),
        }
    }

    /// Cache policy and allocator telemetry.
    pub fn allocator_observation(&self) -> AllocatorObservation {
        let native = self.memory_facts();
        AllocatorObservation {
            cache_policy: self.cache_policy(),
            telemetry: AllocatorTelemetry {
                active_bytes: native.active_allocation_bytes.value().copied(),
                cache_bytes: native.allocator_cache_bytes.value().copied(),
                device_allocated_bytes: native.device_allocated_bytes.value().copied(),
                ..AllocatorTelemetry::default()
            },
        }
    }
}
