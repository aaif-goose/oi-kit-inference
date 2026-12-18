//! Contiguous support of each row in a mel filter bank.

use std::ops::Range;

pub(super) struct MelFilters {
    bands: Vec<Band>,
    weights: Vec<f32>,
}

struct Band {
    first_bin: usize,
    weights: Range<usize>,
}

impl MelFilters {
    /// Walk sorted frequencies and mel edges once. The support of each
    /// triangle includes its complete reduction groups at both ends.
    pub(super) fn triangles<T: Copy + PartialOrd>(
        edges: &[T],
        bins: usize,
        group: usize,
        frequency: impl Fn(usize) -> T,
        weight: impl Fn([T; 3], T) -> f32,
    ) -> Self {
        let mut bands = Vec::with_capacity(edges.len() - 2);
        let mut weights = Vec::with_capacity(bins * 2);
        let (mut first, mut end) = (0, 0);
        for &edges in edges.array_windows::<3>() {
            while first < bins && frequency(first) <= edges[0] {
                first += 1;
            }
            end = end.max(first);
            while end < bins && frequency(end) < edges[2] {
                end += 1;
            }
            let first_bin = first / group * group;
            let last = end.next_multiple_of(group).min(bins);
            let start = weights.len();
            weights.extend((first_bin..last).map(|i| weight(edges, frequency(i))));
            bands.push(Band {
                first_bin,
                weights: start..weights.len(),
            });
        }
        Self { bands, weights }
    }

    pub(super) fn from_dense(mut weights: Vec<f32>, bins: usize) -> Self {
        let mut bands = Vec::with_capacity(weights.len() / bins);
        let mut write = 0;
        for offset in (0..weights.len()).step_by(bins) {
            let row = &weights[offset..offset + bins];
            let first_bin = row.iter().position(|&w| w != 0.0).unwrap_or(bins);
            let len = row[first_bin..]
                .iter()
                .rposition(|&w| w != 0.0)
                .map_or(0, |i| i + 1);
            let start = offset + first_bin;
            weights.copy_within(start..start + len, write);
            bands.push(Band {
                first_bin,
                weights: write..write + len,
            });
            write += len;
        }
        weights.truncate(write);
        weights.shrink_to_fit();
        Self { bands, weights }
    }

    pub(super) fn valid(&self) -> bool {
        self.weights
            .iter()
            .all(|weight| weight.is_finite() && *weight >= 0.0)
    }

    pub(super) fn energies<'a>(&'a self, spectrum: &'a [f32]) -> impl Iterator<Item = f32> + 'a {
        self.project(spectrum, |weights, bins| {
            weights.iter().zip(bins).map(|(w, p)| w * p).sum()
        })
    }

    pub(super) fn grouped_energies<'a>(
        &'a self,
        spectrum: &'a [f32],
    ) -> impl Iterator<Item = f64> + 'a {
        self.project(spectrum, |weights, bins| {
            let mut weighted = weights.iter().zip(bins).map(|(w, p)| w * p);
            let mut total = 0.0f64;
            for _ in 0..weights.len() / 4 {
                let [a, b, c, d] = std::array::from_fn(|_| weighted.next().unwrap());
                total += f64::from(((a + b) + c) + d);
            }
            total + weighted.map(f64::from).sum::<f64>()
        })
    }

    fn project<'a, T: From<f32> + 'a>(
        &'a self,
        spectrum: &'a [f32],
        dot: impl Fn(&[f32], &[f32]) -> T + 'a,
    ) -> impl Iterator<Item = T> + 'a {
        // A finite PCM input can overflow during the FFT or power calculation.
        // An omitted zero times infinity or NaN contributes NaN to the dense dot.
        let nonfinite = spectrum.iter().position(|v| !v.is_finite()).map(|first| {
            (
                first,
                spectrum.iter().rposition(|v| !v.is_finite()).unwrap(),
            )
        });
        self.bands.iter().map(move |band| {
            let weights = &self.weights[band.weights.clone()];
            let end = band.first_bin + weights.len();
            if nonfinite.is_some_and(|(first, last)| first < band.first_bin || last >= end) {
                return T::from(f32::NAN);
            }
            dot(weights, &spectrum[band.first_bin..end])
        })
    }
}
