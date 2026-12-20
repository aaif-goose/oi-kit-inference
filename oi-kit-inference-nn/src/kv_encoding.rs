//! Portable row codecs for live attention state. Each row is independently
//! decodable, so truncation and page splitting never require requantization.

use half::{bf16, f16};
use oi_kit_inference_checkpoint::StoredDtype;
use rand::{distr::Open01, RngExt, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

/// Physical encoding of one head vector at one token position.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum KvEncoding {
    /// Keep the native floating-point tensor.
    #[default]
    Dense,
    /// Per-vector minimum and maximum with 256 evenly spaced levels.
    AffineInt8,
    /// Per-vector minimum and maximum with 16 evenly spaced levels.
    AffineInt4,
    /// TurboQuant-MSE with eight Lloyd-Max levels and a shared random rotation.
    TurboQuant3,
    /// TurboQuant-MSE with sixteen Lloyd-Max levels and a shared random rotation.
    TurboQuant4,
    /// TurboQuant-PROD with three MSE bits and one residual sign per channel.
    TurboQuantProd4,
    /// Three-bit centroid codes with a seeded signed Walsh-Hadamard basis.
    /// Non-power-of-two widths use the original orthogonal codec.
    Hadamard3,
    /// Four-bit version of the signed Walsh-Hadamard codec.
    Hadamard4,
}

/// Independent physical layouts for keys and values.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvCompression {
    /// Encoding for each key vector.
    pub keys: KvEncoding,
    /// Encoding for each value vector.
    pub values: KvEncoding,
}

impl KvCompression {
    /// Selects one encoding for both operands.
    pub const fn uniform(encoding: KvEncoding) -> Self {
        Self {
            keys: encoding,
            values: encoding,
        }
    }

    /// Whether both operands use ordinary tensor storage.
    pub fn is_dense(&self) -> bool {
        *self == Self::default()
    }
}

/// Invalid row layout or numerical input.
#[derive(Debug, thiserror::Error)]
#[error("invalid KV encoding: {0}")]
pub struct EncodingError(&'static str);

impl KvEncoding {
    fn bits(self) -> usize {
        match self {
            Self::Dense => 0,
            Self::AffineInt8 => 8,
            Self::AffineInt4 | Self::Hadamard4 | Self::TurboQuant4 | Self::TurboQuantProd4 => 4,
            Self::TurboQuant3 | Self::Hadamard3 => 3,
        }
    }

    fn turbo(self) -> bool {
        matches!(
            self,
            Self::TurboQuant3
                | Self::TurboQuant4
                | Self::TurboQuantProd4
                | Self::Hadamard3
                | Self::Hadamard4
        )
    }

    /// Only power-of-two widths have an exact, unpadded butterfly.
    pub fn uses_hadamard(self, width: usize) -> bool {
        matches!(self, Self::Hadamard3 | Self::Hadamard4) && width.is_power_of_two()
    }

    fn tag(self, width: usize) -> u8 {
        match self {
            Self::TurboQuantProd4 => 0xc4,
            _ if self.uses_hadamard(width) => 0xa0 | self.bits() as u8,
            _ if self.turbo() => 0x80 | self.bits() as u8,
            _ => self.bits() as u8,
        }
    }

    /// Packed byte extent including the four-byte layout tag and FP32 metadata.
    /// Dense operands keep their original native layout and return None.
    pub fn packed_bytes(self, width: usize) -> Result<Option<usize>, EncodingError> {
        if self == Self::Dense {
            return Ok(None);
        }
        if width == 0 || width > u16::MAX as usize || (self.turbo() && width > 512) {
            return Err(EncodingError("unsupported head width"));
        }
        let metadata = if self.turbo() && self != Self::TurboQuantProd4 {
            8
        } else {
            12
        };
        Ok(Some(metadata + (width * self.bits()).div_ceil(8)))
    }
}

fn scalar(dtype: &StoredDtype) -> Result<(u8, usize), EncodingError> {
    match dtype {
        StoredDtype::F32 => Ok((1, 4)),
        StoredDtype::F16 => Ok((2, 2)),
        StoredDtype::BF16 => Ok((3, 2)),
        _ => Err(EncodingError("expected F32, F16 or BF16")),
    }
}

/// Immutable transform shared across all rows of the same layout.
#[derive(Debug)]
pub struct KvRowCodec {
    header: [u8; 4],
    packed: usize,
    width: usize,
    element: usize,
    bits: usize,
    rotation: Vec<f64>,
    levels: Vec<f64>,
    projection: Vec<f64>,
}

/// Shared Metal arithmetic for native row packing and reconstruction.
/// Each entry point uses one 32-lane SIMD group per row, up to 512 channels.
pub const METAL_SOURCE: &str = include_str!("kv_encoding.metal");

impl KvRowCodec {
    /// Little-endian width followed by scalar type and encoding identifier.
    pub fn header(&self) -> [u8; 4] {
        self.header
    }

    /// Native transform input shared by rows of this layout. Prefix fields
    /// are width, stride, scalar tag, codec tag and centroid count, followed
    /// by the centroids, rotation (sign vector or dense rows) and optional QJL projection.
    pub fn transform_table(&self) -> Vec<f32> {
        let mut table = vec![
            self.width as f32,
            self.packed as f32,
            self.header[2] as f32,
            self.header[3] as f32,
            self.levels.len() as f32,
        ];
        table.extend(
            self.levels
                .iter()
                .chain(&self.rotation)
                .chain(&self.projection)
                .map(|&x| x as f32),
        );
        table
    }

    /// Validates storage geometry before dispatching one group per logical row.
    pub fn native_shape(
        &self,
        shape: &[i32],
        dtype: &StoredDtype,
        encode: bool,
    ) -> Result<Option<(Vec<i32>, i32)>, EncodingError> {
        if self.width > 512 {
            return Ok(None);
        }
        let mut shape = shape.to_vec();
        let (last, leading) = shape
            .split_last_mut()
            .ok_or(EncodingError("missing row axis"))?;
        if encode {
            if *last != self.width as i32 || scalar(dtype)?.0 != self.header[2] {
                return Err(EncodingError("wrong logical input layout"));
            }
            *last = self.packed as i32;
        } else {
            if *last != self.packed as i32 || *dtype != StoredDtype::U8 {
                return Err(EncodingError("wrong physical input layout"));
            }
            *last = self.width as i32;
        }
        let rows = leading
            .iter()
            .try_fold(1i32, |n, &d| n.checked_mul(d))
            .filter(|&n| n > 0 && n <= i32::MAX / 32)
            .ok_or(EncodingError("invalid native row count"))?;
        Ok(Some((shape, rows)))
    }

    /// Builds a packed codec. Dense tensors bypass row conversion.
    pub fn new(
        encoding: KvEncoding,
        width: usize,
        dtype: &StoredDtype,
    ) -> Result<Self, EncodingError> {
        let packed = encoding
            .packed_bytes(width)?
            .ok_or(EncodingError("dense row"))?;
        let (tag, element) = scalar(dtype)?;
        let [lo, hi] = (width as u16).to_le_bytes();
        let bits = encoding.bits();
        let prod = encoding == KvEncoding::TurboQuantProd4;
        let projection = if prod {
            gaussian(width, 0x514a_4c01)
        } else {
            vec![]
        };
        let (rotation, levels) = if encoding.turbo() {
            (
                if encoding.uses_hadamard(width) {
                    let mut rng = ChaCha8Rng::seed_from_u64(0x4b56_5748);
                    (0..width)
                        .map(|_| if rng.random::<bool>() { 1. } else { -1. })
                        .collect()
                } else {
                    rotation(width)
                },
                codebook(width, 1 << (bits - usize::from(prod))),
            )
        } else {
            (vec![], vec![])
        };
        Ok(Self {
            header: [lo, hi, tag, encoding.tag(width)],
            projection,
            packed,
            width,
            element,
            bits,
            rotation,
            levels,
        })
    }

    /// Reads the logical extent and scalar type before allocating a decoded page.
    pub fn layout(encoding: KvEncoding, row: &[u8]) -> Result<(usize, StoredDtype), EncodingError> {
        let [lo, hi, tag, kind, ..] = *row else {
            return Err(EncodingError("short header"));
        };
        let width = u16::from_le_bytes([lo, hi]) as usize;
        if encoding.packed_bytes(width)? != Some(row.len()) || kind != encoding.tag(width) {
            return Err(EncodingError("mismatched row extent or encoding"));
        }
        let dtype = match tag {
            1 => StoredDtype::F32,
            2 => StoredDtype::F16,
            3 => StoredDtype::BF16,
            _ => return Err(EncodingError("unknown scalar type")),
        };
        Ok((width, dtype))
    }

    /// Encodes complete contiguous native floating-point rows into byte rows.
    pub fn encode(&self, input: &[u8], output: &mut [u8]) -> Result<(), EncodingError> {
        let stride = self.width * self.element;
        if !input.len().is_multiple_of(stride)
            || (input.len() / stride).checked_mul(self.packed) != Some(output.len())
        {
            return Err(EncodingError("wrong encode buffer length"));
        }
        let mut x = vec![0.; self.width];
        let mut residual = vec![
            0.;
            if self.projection.is_empty() {
                0
            } else {
                self.width
            }
        ];
        for (src, dst) in input
            .chunks_exact(stride)
            .zip(output.chunks_exact_mut(self.packed))
        {
            for (v, b) in x.iter_mut().zip(src.chunks_exact(self.element)) {
                let value = match self.header[2] {
                    1 => f32::from_ne_bytes(b.try_into().unwrap()),
                    2 => f16::from_ne_bytes(b.try_into().unwrap()).to_f32(),
                    _ => bf16::from_ne_bytes(b.try_into().unwrap()).to_f32(),
                };
                if !value.is_finite() {
                    return Err(EncodingError("nonfinite KV input"));
                }
                *v = f64::from(value);
            }
            dst.fill(0);
            dst[..4].copy_from_slice(&self.header);
            if self.rotation.is_empty() {
                let min = x.iter().copied().fold(f64::INFINITY, f64::min);
                let max = x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                dst[4..8].copy_from_slice(&(min as f32).to_le_bytes());
                dst[8..12].copy_from_slice(&(max as f32).to_le_bytes());
                let scale = if min == max {
                    0.
                } else {
                    ((1 << self.bits) - 1) as f64 / (max - min)
                };
                for (i, &v) in x.iter().enumerate() {
                    put(
                        &mut dst[12..],
                        i * self.bits,
                        self.bits,
                        ((v - min) * scale).round() as u8,
                    );
                }
            } else {
                let norm = dot(&x, &x).sqrt();
                if !(norm as f32).is_finite() {
                    return Err(EncodingError("norm overflow"));
                }
                dst[4..8].copy_from_slice(&(norm as f32).to_le_bytes());
                if !residual.is_empty() {
                    residual.copy_from_slice(&x);
                }
                let fast = self.header[3] & 0xf0 == 0xa0;
                if fast {
                    hadamard(&mut x, &self.rotation, false);
                }
                for i in 0..self.width {
                    let row = if fast {
                        &[][..]
                    } else {
                        &self.rotation[i * self.width..(i + 1) * self.width]
                    };
                    let a = if fast { x[i] } else { dot(row, &x) };
                    let v = if norm == 0. { 0. } else { a / norm };
                    let code = self
                        .levels
                        .windows(2)
                        .position(|p| 2. * v <= p[0] + p[1])
                        .unwrap_or(self.levels.len() - 1);
                    put(&mut dst[8..], i * self.bits, self.bits, code as u8);
                    let value = self.levels[code] * f64::from(norm as f32);
                    for (r, a) in residual.iter_mut().zip(row) {
                        *r -= value * a;
                    }
                }
                if !residual.is_empty() {
                    let gamma = dot(&residual, &residual).sqrt() as f32;
                    if !gamma.is_finite() {
                        return Err(EncodingError("residual norm overflow"));
                    }
                    dst[self.packed - 4..].copy_from_slice(&gamma.to_le_bytes());
                    for (i, row) in self.projection.chunks_exact(self.width).enumerate() {
                        put(
                            &mut dst[8..],
                            i * self.bits + 3,
                            1,
                            u8::from(dot(row, &residual) >= 0.),
                        );
                    }
                }
            }
        }
        Ok(())
    }

    /// Restores dense rows in the original scalar type, applying the transpose
    /// rotation only for TurboQuant-MSE.
    pub fn decode(&self, input: &[u8], output: &mut [u8]) -> Result<(), EncodingError> {
        let stride = self.width * self.element;
        if !input.len().is_multiple_of(self.packed)
            || (input.len() / self.packed).checked_mul(stride) != Some(output.len())
        {
            return Err(EncodingError("wrong decode buffer length"));
        }
        let mut x = vec![0.; self.width];
        for (src, dst) in input
            .chunks_exact(self.packed)
            .zip(output.chunks_exact_mut(stride))
        {
            if src[..4] != self.header {
                return Err(EncodingError("inconsistent row headers"));
            }
            let first = f32::from_le_bytes(src[4..8].try_into().unwrap()) as f64;
            if self.rotation.is_empty() {
                let max = f32::from_le_bytes(src[8..12].try_into().unwrap()) as f64;
                let step = (max - first) / ((1 << self.bits) - 1) as f64;
                for (i, v) in x.iter_mut().enumerate() {
                    *v = first + step * get(&src[12..], i * self.bits, self.bits) as f64;
                }
            } else {
                x.fill(0.);
                if self.header[3] & 0xf0 == 0xa0 {
                    for (i, v) in x.iter_mut().enumerate() {
                        *v = first * self.levels[get(&src[8..], i * self.bits, self.bits)];
                    }
                    hadamard(&mut x, &self.rotation, true);
                } else {
                    for (i, row) in self.rotation.chunks_exact(self.width).enumerate() {
                        let code = get(&src[8..], i * self.bits, self.bits);
                        let v = first * self.levels[code & (self.levels.len() - 1)];
                        for (y, r) in x.iter_mut().zip(row) {
                            *y += v * r;
                        }
                    }
                }
                if !self.projection.is_empty() {
                    let gamma = f32::from_le_bytes(src[self.packed - 4..].try_into().unwrap());
                    let scale =
                        std::f64::consts::FRAC_PI_2.sqrt() * f64::from(gamma) / self.width as f64;
                    for (i, row) in self.projection.chunks_exact(self.width).enumerate() {
                        let sign = get(&src[8..], i * self.bits + 3, 1);
                        let v = if sign == 0 { -scale } else { scale };
                        for (y, r) in x.iter_mut().zip(row) {
                            *y += v * r;
                        }
                    }
                }
            }
            for (&v, b) in x.iter().zip(dst.chunks_exact_mut(self.element)) {
                let v = v as f32;
                if !v.is_finite() {
                    return Err(EncodingError("nonfinite decoded KV value"));
                }
                match self.header[2] {
                    1 => b.copy_from_slice(&v.to_ne_bytes()),
                    2 => b.copy_from_slice(&f16::from_f32(v.clamp(-65504., 65504.)).to_ne_bytes()),
                    _ => b.copy_from_slice(
                        &bf16::from_f32(v.clamp(bf16::MIN.to_f32(), bf16::MAX.to_f32()))
                            .to_ne_bytes(),
                    ),
                }
            }
        }
        Ok(())
    }
}

fn put(out: &mut [u8], bit: usize, bits: usize, v: u8) {
    out[bit / 8] |= v << (bit % 8);
    if bit % 8 + bits > 8 {
        out[bit / 8 + 1] |= v >> (8 - bit % 8);
    }
}
fn get(input: &[u8], bit: usize, bits: usize) -> usize {
    let mut v = input[bit / 8] >> (bit % 8);
    if bit % 8 + bits > 8 {
        v |= input[bit / 8 + 1] << (8 - bit % 8);
    }
    v as usize & ((1 << bits) - 1)
}
// Forward H D and inverse D H, with H normalized and D a diagonal sign matrix.
fn hadamard(x: &mut [f64], signs: &[f64], inverse: bool) {
    if !inverse {
        for (v, s) in x.iter_mut().zip(signs) {
            *v *= s;
        }
    }
    let mut step = 1;
    while step < x.len() {
        for block in x.chunks_exact_mut(2 * step) {
            let (lo, hi) = block.split_at_mut(step);
            for (a, b) in lo.iter_mut().zip(hi) {
                (*a, *b) = (*a + *b, *a - *b);
            }
        }
        step *= 2;
    }
    let scale = (x.len() as f64).sqrt().recip();
    for (v, s) in x.iter_mut().zip(signs) {
        *v *= if inverse { scale * s } else { scale };
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn gaussian(d: usize, seed: u64) -> Vec<f64> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut matrix = vec![0.; d * d];
    for x in &mut matrix {
        let u: f64 = rng.sample(Open01);
        let v: f64 = rng.sample(Open01);
        *x = (-2. * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
    }
    matrix
}

// Orthonormalize independent standard Gaussian rows (Haar distribution).
// A fixed seed keeps the basis independent of append order and branch history.
fn rotation(d: usize) -> Vec<f64> {
    let mut matrix = gaussian(d, 0x4b56_0001);
    for i in 0..d {
        let (prior, rest) = matrix.split_at_mut(i * d);
        let row = &mut rest[..d];
        for r in prior.chunks_exact(d) {
            let projection = dot(row, r);
            for (v, a) in row.iter_mut().zip(r) {
                *v -= projection * a;
            }
        }
        let norm = dot(row, row).sqrt();
        for x in row {
            *x /= norm;
        }
    }
    matrix
}

// Lloyd-Max centroids for a coordinate on the unit sphere. With x=sin(t)
// the probability measure is proportional to cos(t)^(d-2) dt. Prefix
// integrals give constant-time conditional means for each quantization bin.
fn codebook(d: usize, n: usize) -> Vec<f64> {
    if d == 1 {
        return vec![-1., 1.];
    }
    const STEPS: usize = 32768;
    let mut integrals = vec![(0., 0.); STEPS + 1];
    let dt = std::f64::consts::PI / STEPS as f64;
    for i in 0..STEPS {
        let t = (i as f64 + 0.5) * dt - std::f64::consts::FRAC_PI_2;
        let w = t.cos().powi(d as i32 - 2);
        let (mass, moment) = integrals[i];
        integrals[i + 1] = (mass + w, moment + w * t.sin());
    }
    let bound = (3. / (d as f64).sqrt()).min(1.);
    let mut levels: Vec<_> = (0..n)
        .map(|i| bound * ((2 * i + 1) as f64 / n as f64 - 1.))
        .collect();
    for _ in 0..256 {
        let mut start = 0;
        let mut changed = false;
        for i in 0..n {
            let end = if i + 1 == n {
                STEPS
            } else {
                ((((levels[i] + levels[i + 1]) * 0.5).asin() + std::f64::consts::FRAC_PI_2) / dt)
                    .round() as usize
            };
            let (m, x) = integrals[start];
            let (mass, moment) = integrals[end];
            let next = (moment - x) / (mass - m);
            changed |= next != levels[i];
            levels[i] = next;
            start = end;
        }
        if !changed {
            break;
        }
    }
    levels
}

/// Native transform parameters for a paged attention scan. Dense operands
/// have no table. Transient inputs are always supplied in logical form.
#[derive(Clone)]
pub struct PackedKv<T> {
    /// Physical key codec, independent of whether Q is already transformed.
    pub key_encoding: KvEncoding,
    /// Physical value codec for selecting independently addressable channels.
    pub value_encoding: KvEncoding,
    /// FP32 scans in the signed Hadamard basis rotate Q and undo V once.
    pub rotated: [bool; 2],
    /// Key parameters for physical byte rows.
    pub keys: Option<T>,
    /// Value parameters for physical byte rows.
    pub values: Option<T>,
    /// Original K and V channel counts, respectively.
    pub widths: [i32; 2],
    /// Logical precision before promotion into the dot products.
    pub dtype: StoredDtype,
}
impl<T> PackedKv<T> {
    /// Choose a lane-parallel reduction only when each V coordinate is
    /// independently readable. Ordered products use their own reduction plan.
    pub fn parallel_product_threads(&self, grid: &PackedAttentionGrid) -> Option<i32> {
        if self.rotated[1]
            || matches!(
                self.value_encoding,
                KvEncoding::AffineInt4 | KvEncoding::AffineInt8
            )
        {
            grid.parallel_threads
        } else {
            None
        }
    }

    /// Bounds the on-chip tiles and the 32-lane score dot.
    pub fn supports_grid(&self, query_width: i32) -> bool {
        let [k, v] = self.widths;
        k == query_width
            && (1..=256).contains(&k)
            && (1..=256).contains(&v)
            && (self.keys.is_none() || k % 32 == 0)
            && matches!(
                self.dtype,
                StoredDtype::BF16 | StoredDtype::F16 | StoredDtype::F32
            )
    }
}

/// Checked grid for grouped-query packed attention. Each bank consists of
/// all the query rows that share one physical KV head.
pub struct PackedAttentionGrid {
    parallel_threads: Option<i32>,
    /// Query rows per KV bank.
    pub rows: i32,
    /// One SIMD group per key and tile of 32 query rows.
    pub score_threads: i32,
    /// Independent page product with one FP32 accumulator per output.
    pub product_threads: i32,
    /// Eight SIMD groups per tile of 1024 output elements. Small decode
    /// tiles assign a separate threadgroup to each reduction lane.
    pub value_threads: i32,
}

impl PackedAttentionGrid {
    /// Validates contiguous logical [batch, heads, tokens, channels] geometry
    /// (the first three query axes and all packed axes) and all 32-bit shader row and dispatch indices.
    pub fn new(query: &[i32], packed: &[i32], features: i32) -> Option<Self> {
        let &[b, h, q] = query else { return None };
        let &[batch, k, t, s] = packed else {
            return None;
        };
        if b != batch
            || [b, h, q, k, t, s, features].into_iter().any(|n| n <= 0)
            || h % k != 0
            || features > 256
        {
            return None;
        }
        let banks = b.checked_mul(k)?;
        let rows = (h / k).checked_mul(q)?;
        let score_threads = banks
            .checked_mul(t)?
            .checked_mul((rows - 1) / 32 + 1)?
            .checked_mul(32)?;
        let count = rows.checked_mul(features)?;
        let groups = if count <= 256 && t >= 32 {
            4
        } else {
            (count - 1) / 1024 + 1
        };
        let value_threads = banks.checked_mul(groups)?.checked_mul(256)?;
        Some(Self {
            rows,
            score_threads,
            // Decode has few output rows per KV bank. Spend a SIMD group
            // per output when each lane can read at least one position.
            // Longer query tiles amortize reconstruction across many rows.
            parallel_threads: if q == 1 && t >= 32 && rows <= 8 {
                banks.checked_mul(count).and_then(|n| n.checked_mul(32))
            } else {
                None
            },
            product_threads: banks
                .checked_mul((count - 1) / 1024 + 1)?
                .checked_mul(256)?,
            value_threads,
        })
    }
}

/// Checked device geometry for a bounded, fully visible single-query scan.
/// A split covers at most 32 tokens. Each pair of adjacent GQA rows shares
/// their physical key and value loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashPages {
    /// Width, channels, GQA rows, split count, K/V tags, scale and sweep.
    pub args: [i32; 8],
    /// Logical partial layout [batch, query heads, splits, channels + 2].
    pub shape: [i32; 4],
    /// Threads for independent split and final reduction launches.
    pub threads: [i32; 2],
}
impl FlashPages {
    /// Builds a plan for contiguous, identically sized and laid-out pages.
    /// Sweep zero is online, one computes normalization, two applies it.
    pub fn new<T>(
        q: &[i32],
        k: &[i32],
        v: &[i32],
        pages: usize,
        packed: Option<&PackedKv<T>>,
        scale: f32,
        sweep: i32,
    ) -> Option<Self> {
        let &[b, h, 1, d] = q else { return None };
        let &[batch, heads, width, _] = k else {
            return None;
        };
        if !(1..=8).contains(&pages)
            || b != batch
            || b <= 0
            || heads <= 0
            || h <= 0
            || h % heads != 0
            || !matches!(d, 64 | 128)
            || !(32..=4096).contains(&width)
            || v.len() != 4
            || k[..3] != v[..3]
            || !(0..=2).contains(&sweep)
        {
            return None;
        }
        let enc = match packed {
            None => [KvEncoding::Dense; 2],
            Some(p) if p.dtype == StoredDtype::F32 && p.widths == [d; 2] => {
                [p.key_encoding, p.value_encoding]
            }
            _ => return None,
        };
        let mut tags = [0; 2];
        for i in 0..2 {
            if enc[i].turbo() && !enc[i].uses_hadamard(d as usize) {
                return None;
            }
            if enc[i].packed_bytes(d as usize).ok()?.unwrap_or(d as usize) != [k, v][i][3] as usize
            {
                return None;
            }
            tags[i] = i32::from(enc[i].tag(d as usize));
        }
        let rows = h / heads;
        let splits = (width + 31) / 32 * pages as i32;
        let groups = b.checked_mul(heads)?.checked_mul((rows - 1) / 2 + 1)?;
        let outputs = b.checked_mul(h)?.checked_mul(d + 2)?;
        outputs.checked_mul(splits)?;
        Some(Self {
            args: [
                width,
                d,
                rows,
                splits,
                tags[0],
                tags[1],
                scale.to_bits() as i32,
                sweep,
            ],
            shape: [b, h, splits, d + 2],
            threads: [
                groups.checked_mul(splits)?.checked_mul(32)?,
                outputs.checked_mul(32)?,
            ],
        })
    }
    /// Immutable device table. Each split references a bound page slot and
    /// an offset, independently of the physical address of its current lease.
    pub fn table(&self) -> Vec<i32> {
        let per = (self.args[0] + 31) / 32;
        self.args
            .into_iter()
            .chain((0..self.args[3]).map(|s| ((s / per) << 16) | ((s % per) * 32)))
            .collect()
    }
    /// FP32 partials plus the merged output.
    pub fn workspace(&self) -> u64 {
        self.shape.into_iter().map(|x| x as u64).product::<u64>() * 4 + self.threads[1] as u64 / 8
    }
}
