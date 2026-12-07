//! Per-request measurements of the cost of emitting committed tokens.
use std::time::Duration;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct DraftCost {
    pub(super) action_time: Duration,
    pub(super) fallback_at: Option<usize>,
    calibration_rounds: usize,
    target_samples: [Duration; 8],
    confirming_loss: bool,
    draft_rounds: usize,
    draft_time: Duration,
    draft_tokens_emitted: usize,
    initial_rounds: [(Duration, usize); 4],
}

impl DraftCost {
    pub(super) fn target_only(&self) -> bool {
        self.fallback_at.is_some()
            || (self.draft_rounds > self.initial_rounds.len()
                && self.calibration_rounds < 2 + self.target_samples.len())
    }

    fn target_seconds(&self) -> f64 {
        let mut target = self.target_samples;
        target.sort_unstable();
        (target[3] + target[4]).as_secs_f64() / 2.
    }

    // Require a substantial loss even when the most unfavorable round is omitted.
    fn initial_trial_loses(&self) -> bool {
        let threshold = self.target_seconds() * 1.20;
        threshold > 0.
            && self.initial_rounds.iter().all(|&(elapsed, emitted)| {
                (self.draft_time - elapsed).as_secs_f64()
                    > threshold * (self.draft_tokens_emitted - emitted) as f64
            })
    }

    pub(super) fn finish_round(&mut self, emitted: usize, position: usize) {
        let elapsed = std::mem::take(&mut self.action_time);
        if self.fallback_at.is_some() {
            return;
        }
        if self.target_only() {
            if let Some(index) = self.calibration_rounds.checked_sub(2) {
                self.target_samples[index] = elapsed;
            }
            self.calibration_rounds += 1;
            if !self.target_only() && !self.confirming_loss && self.initial_trial_loses() {
                self.fallback_at = Some(position);
            }
            return;
        }
        self.draft_rounds += 1;
        // First use can include compilation and assistant initialization.
        if self.draft_rounds == 1 {
            return;
        }
        self.draft_time += elapsed;
        self.draft_tokens_emitted += emitted;
        if let Some(sample) = self.initial_rounds.get_mut(self.draft_rounds - 2) {
            *sample = (elapsed, emitted);
        }
        if (self.draft_rounds - 1).is_multiple_of(32) {
            let baseline = self.target_seconds();
            let drafted = self.draft_time.as_secs_f64() / self.draft_tokens_emitted as f64;
            let loses = baseline > 0. && drafted > baseline * 1.03;
            if loses && self.confirming_loss {
                self.fallback_at = Some(position);
            } else if loses {
                // Refresh the target baseline at the current position. Only a
                // second, independent window can confirm a persistent loss.
                self.calibration_rounds = 0;
            }
            self.confirming_loss = loses;
            self.draft_time = Duration::ZERO;
            self.draft_tokens_emitted = 0;
        }
    }
}
