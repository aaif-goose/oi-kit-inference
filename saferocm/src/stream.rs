use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use saferocm_sys as sys;

use crate::device::{activate, Device};
use crate::error::{hip_check, Error, Result};

/// A non-blocking HIP stream on one device.
///
/// Work submitted to a stream runs in submission order and asynchronously to
/// the host. Streams do not synchronize with the legacy null stream.
///
/// `Stream` is `Send` and `Sync`: the HIP runtime serializes submissions to
/// one stream internally, and the handle is only destroyed on drop.
pub struct Stream {
    device: Device,
    raw: sys::hipStream_t,
    id: u64,
}

static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(0);

// SAFETY: see the type documentation; the handle is an opaque runtime object
// that HIP allows to be used from any host thread.
unsafe impl Send for Stream {}
// SAFETY: as above; all methods take `&self` and only pass the handle to
// thread-safe HIP entry points.
unsafe impl Sync for Stream {}

impl Stream {
    /// Creates a stream with `hipStreamNonBlocking`.
    pub fn new(device: &Device) -> Result<Self> {
        let hip = device.activate()?;
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out-pointer and flag.
        hip_check(
            unsafe { hip.hipStreamCreateWithFlags(&mut raw, sys::hipStreamNonBlocking) },
            "hipStreamCreateWithFlags",
        )?;
        Ok(Self {
            device: device.clone(),
            raw,
            id: NEXT_STREAM_ID.fetch_add(1, Ordering::Relaxed),
        })
    }

    pub fn device(&self) -> &Device {
        &self.device
    }

    pub(crate) fn raw(&self) -> sys::hipStream_t {
        self.raw
    }

    /// An identity for this stream, unique for the life of the process.
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Blocks until all work submitted so far completes.
    pub fn synchronize(&self) -> Result<()> {
        let hip = self.device.activate()?;
        // SAFETY: `raw` is a live stream.
        hip_check(
            unsafe { hip.hipStreamSynchronize(self.raw) },
            "hipStreamSynchronize",
        )
    }

    /// Whether all submitted work has completed, without blocking.
    pub fn is_idle(&self) -> Result<bool> {
        let hip = self.device.activate()?;
        // SAFETY: `raw` is a live stream.
        ready(unsafe { hip.hipStreamQuery(self.raw) }, "hipStreamQuery")
    }

    /// Records a new event after all work submitted so far.
    pub fn record(&self) -> Result<Arc<Event>> {
        let event = Event::new(&self.device, false)?;
        event.record(self)?;
        Ok(Arc::new(event))
    }

    /// Makes later work on this stream wait for `event` on the device,
    /// without blocking the host. The event may belong to another stream of
    /// the same device or, through peer access, another device.
    pub fn wait(&self, event: &Event) -> Result<()> {
        let hip = self.device.activate()?;
        // SAFETY: both handles are live.
        hip_check(
            unsafe { hip.hipStreamWaitEvent(self.raw, event.raw, 0) },
            "hipStreamWaitEvent",
        )
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(hip) = self.device.activate() {
            // SAFETY: `raw` is live and dropped exactly once. HIP lets pending
            // work finish before releasing the stream's resources.
            unsafe {
                hip.hipStreamDestroy(self.raw);
            }
        }
    }
}

/// A HIP event, used as the completion marker for submitted work.
///
/// Events hold only their device ordinal, not a [`Device`], so that the
/// allocator's retirement queue can own events without a reference cycle.
///
/// `Event` is `Send` and `Sync` for the same reason as [`Stream`].
pub struct Event {
    ordinal: i32,
    raw: sys::hipEvent_t,
    timing: bool,
}

// SAFETY: the event handle is an opaque runtime object usable from any host
// thread.
unsafe impl Send for Event {}
// SAFETY: as above; query, synchronize and record are thread-safe in HIP.
unsafe impl Sync for Event {}

impl Event {
    /// Creates an event. Without `timing` it uses `hipEventDisableTiming`,
    /// which makes recording and querying cheaper.
    pub fn new(device: &Device, timing: bool) -> Result<Self> {
        let hip = device.activate()?;
        let flags = if timing {
            sys::hipEventDefault
        } else {
            sys::hipEventDisableTiming
        };
        let mut raw = std::ptr::null_mut();
        // SAFETY: valid out-pointer and flags.
        hip_check(
            unsafe { hip.hipEventCreateWithFlags(&mut raw, flags) },
            "hipEventCreateWithFlags",
        )?;
        Ok(Self {
            ordinal: device.ordinal(),
            raw,
            timing,
        })
    }

    /// Records the event after all work submitted to `stream` so far.
    pub fn record(&self, stream: &Stream) -> Result<()> {
        if stream.device().ordinal() != self.ordinal {
            return Err(Error::DeviceMismatch(
                self.ordinal,
                stream.device().ordinal(),
            ));
        }
        let hip = activate(self.ordinal)?;
        // SAFETY: both handles are live and on the same device.
        hip_check(
            unsafe { hip.hipEventRecord(self.raw, stream.raw()) },
            "hipEventRecord",
        )
    }

    /// Whether the recorded work has completed, without blocking. An event
    /// that was never recorded counts as complete.
    pub fn is_complete(&self) -> Result<bool> {
        let hip = activate(self.ordinal)?;
        // SAFETY: `raw` is live.
        ready(unsafe { hip.hipEventQuery(self.raw) }, "hipEventQuery")
    }

    /// Blocks until the recorded work completes.
    pub fn synchronize(&self) -> Result<()> {
        let hip = activate(self.ordinal)?;
        // SAFETY: `raw` is live.
        hip_check(
            unsafe { hip.hipEventSynchronize(self.raw) },
            "hipEventSynchronize",
        )
    }

    /// Milliseconds between two completed timing events.
    pub fn elapsed_ms(&self, end: &Event) -> Result<f32> {
        if !self.timing || !end.timing {
            return Err(Error::InvalidArgument(
                "elapsed time needs events created with timing".into(),
            ));
        }
        let hip = activate(self.ordinal)?;
        let mut ms = 0.0f32;
        // SAFETY: valid out-pointer and live events.
        hip_check(
            unsafe { hip.hipEventElapsedTime(&mut ms, self.raw, end.raw) },
            "hipEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(hip) = activate(self.ordinal) {
            // SAFETY: `raw` is live and dropped exactly once.
            unsafe {
                hip.hipEventDestroy(self.raw);
            }
        }
    }
}

fn ready(code: sys::hipError_t, call: &'static str) -> Result<bool> {
    if code == sys::hipErrorNotReady {
        Ok(false)
    } else {
        hip_check(code, call).map(|()| true)
    }
}
