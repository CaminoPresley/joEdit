#![allow(dead_code)]

use crate::loop_mode::LoopMode;
use crate::synthesizer_settings::SynthesizerSettings;

// In this class, fixed-point numbers are used for speed-up.
// A fixed-point number is expressed by Int64, whose lower 24 bits represent the fraction part,
// and the rest represent the integer part.
// For clarity, fixed-point number variables have a suffix "_fp".

#[derive(Debug)]
#[non_exhaustive]
pub(crate) struct Oscillator {
    synthesizer_sample_rate: i32,

    loop_mode: LoopMode,
    sample_sample_rate: i32,
    start: i32,
    end: i32,
    start_loop: i32,
    end_loop: i32,
    root_key: i32,

    tune: f32,
    pitch_change_scale: f32,
    sample_rate_ratio: f32,

    looping: bool,
    looped: bool, // joEdit: the loop has gone round at least once

    position_fp: i64,
}

impl Oscillator {
    const FRAC_BITS: i32 = 24;
    const FRAC_UNIT: i64 = 1_i64 << Oscillator::FRAC_BITS;

    pub(crate) fn new(settings: &SynthesizerSettings) -> Self {
        Self {
            synthesizer_sample_rate: settings.sample_rate,
            loop_mode: LoopMode::NoLoop,
            sample_sample_rate: 0,
            start: 0,
            end: 0,
            start_loop: 0,
            end_loop: 0,
            root_key: 0,
            tune: 0_f32,
            pitch_change_scale: 0_f32,
            sample_rate_ratio: 0_f32,
            looping: false,
            looped: false,
            position_fp: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn start(
        &mut self,
        loop_mode: LoopMode,
        sample_rate: i32,
        start: i32,
        end: i32,
        start_loop: i32,
        end_loop: i32,
        root_key: i32,
        coarse_tune: i32,
        fine_tune: i32,
        scale_tuning: i32,
    ) {
        self.loop_mode = loop_mode;
        self.sample_sample_rate = sample_rate;
        self.start = start;
        self.end = end;
        self.start_loop = start_loop;
        self.end_loop = end_loop;
        self.root_key = root_key;

        self.tune = coarse_tune as f32 + 0.01_f32 * fine_tune as f32;
        self.pitch_change_scale = 0.01_f32 * scale_tuning as f32;
        self.sample_rate_ratio = sample_rate as f32 / self.synthesizer_sample_rate as f32;
        // Looping is disabled when the loop range is invalid (start >= end),
        // so the region plays once instead of reading past the loop (#55).
        self.looping = self.loop_mode != LoopMode::NoLoop && self.start_loop < self.end_loop;
        self.looped = false;
        self.position_fp = (start as i64) << Oscillator::FRAC_BITS;
    }

    pub(crate) fn release(&mut self) {
        if self.loop_mode == LoopMode::LoopUntilNoteOff {
            self.looping = false;
        }
    }

    pub(crate) fn process(&mut self, data: &[i16], block: &mut [f32], pitch: f32) -> bool {
        let pitch_change = self.pitch_change_scale * (pitch - self.root_key as f32) + self.tune;
        let pitch_ratio = self.sample_rate_ratio * 2_f32.powf(pitch_change / 12_f32);
        self.fill_block(data, block, pitch_ratio as f64)
    }

    fn fill_block(&mut self, data: &[i16], block: &mut [f32], pitch_ratio: f64) -> bool {
        let pitch_ratio_fp = (Oscillator::FRAC_UNIT as f64 * pitch_ratio) as i64;

        if self.looping {
            self.fill_block_continuous(data, block, pitch_ratio_fp)
        } else {
            self.fill_block_no_loop(data, block, pitch_ratio_fp)
        }
    }

    // joEdit: samples are read with a windowed sinc (16 points) instead of a straight line between two of them, which
    // dulled the highs and added tones that are not in the sound. A sample played faster than it was recorded is
    // also kept under the highest frequency that fits, so high notes do not fold back as whistles.
    fn fill_block_no_loop(&mut self, data: &[i16], block: &mut [f32], pitch_ratio_fp: i64) -> bool {
        let table = sinc::table(pitch_ratio_fp);
        let (start, end) = (self.start as i64, self.end as i64);
        for t in 0..block.len() {
            let index = self.position_fp >> Oscillator::FRAC_BITS;
            if index >= end {
                if t > 0 {
                    let len = block.len();
                    block[t..len].fill(0_f32);
                    return true;
                } else {
                    return false;
                }
            }

            let first = index - sinc::BEFORE;
            let last = first + sinc::POINTS as i64;
            let row = table.row(self.position_fp);
            block[t] = if first >= start && last <= end {
                sinc::read(row, data[first as usize..last as usize].try_into().unwrap())
            } else {
                // Silence around the sample.
                let around = std::array::from_fn(|k| {
                    let at = first + k as i64;
                    if (start..end).contains(&at) { data[at as usize] } else { 0 }
                });
                sinc::read(row, &around)
            };

            self.position_fp += pitch_ratio_fp;
        }

        true
    }

    fn fill_block_continuous(
        &mut self,
        data: &[i16],
        block: &mut [f32],
        pitch_ratio_fp: i64,
    ) -> bool {
        let table = sinc::table(pitch_ratio_fp);
        let end_loop_fp = (self.end_loop as i64) << Oscillator::FRAC_BITS;
        let (start, start_loop, end_loop) = (self.start as i64, self.start_loop as i64, self.end_loop as i64);
        let loop_length = end_loop - start_loop;
        let loop_length_fp = loop_length << Oscillator::FRAC_BITS;

        for sample in block.iter_mut() {
            while self.position_fp >= end_loop_fp {
                self.position_fp -= loop_length_fp;
                self.looped = true;
            }

            let first = (self.position_fp >> Oscillator::FRAC_BITS) - sinc::BEFORE;
            let last = first + sinc::POINTS as i64;
            let row = table.row(self.position_fp);
            // Before the loop has gone round, the sound before it is what was played into it.
            let from = if self.looped { start_loop } else { start };
            *sample = if first >= from && last <= end_loop {
                sinc::read(row, data[first as usize..last as usize].try_into().unwrap())
            } else {
                // Across the loop's ends: what plays next is the loop's start, what played before is its end.
                let around = std::array::from_fn(|k| {
                    let at = first + k as i64;
                    if at >= end_loop || (self.looped && at < start_loop) {
                        data[(start_loop + (at - start_loop).rem_euclid(loop_length)) as usize]
                    } else if at >= start {
                        data[at as usize]
                    } else {
                        0
                    }
                });
                sinc::read(row, &around)
            };

            self.position_fp += pitch_ratio_fp;
        }

        true
    }
}

// joEdit: windowed sinc tables: one per step of playing speed, each with a row of weights for every fraction between
// two samples.
mod sinc {
    use super::Oscillator;
    use std::sync::OnceLock;

    pub(super) const POINTS: usize = 16;
    pub(super) const BEFORE: i64 = 7; // points before the position's own sample
    const ROW_BITS: i32 = 11;
    const ROWS: usize = 1 << ROW_BITS;
    // Speeds 1x and slower share the first table; then one for every third of an octave, up to 4x.
    const TABLES: usize = 7;
    static ALL: [OnceLock<Table>; TABLES] = [const { OnceLock::new() }; TABLES];

    pub(super) struct Table(Vec<[f32; POINTS]>);

    impl Table {
        fn new(cutoff: f64) -> Table {
            let pi = std::f64::consts::PI;
            // A Kaiser window (beta 7): what should not be heard is 70 dB down.
            let bessel = |x: f64| (1..30).fold((1.0, 1.0), |(sum, term), k| { let t = term * (x / 2.0 / k as f64).powi(2); (sum + t, t) }).0;
            let half = POINTS as f64 / 2.0;
            let rows = (0..ROWS).map(|r| {
                let fraction = r as f64 / ROWS as f64;
                let weights: [f64; POINTS] = std::array::from_fn(|k| {
                    let x = k as f64 - BEFORE as f64 - fraction;
                    let sinc = if x == 0.0 { 1.0 } else { (pi * cutoff * x).sin() / (pi * cutoff * x) };
                    sinc * bessel(7.0 * (1.0 - (x / half).powi(2)).max(0.0).sqrt())
                });
                let sum: f64 = weights.iter().sum(); // every row passes a steady level unchanged
                weights.map(|w| (w / sum / 32768.0) as f32)
            });
            Table(rows.collect())
        }

        #[inline(always)]
        pub(super) fn row(&self, position_fp: i64) -> &[f32; POINTS] {
            &self.0[(position_fp >> (Oscillator::FRAC_BITS - ROW_BITS)) as usize & (ROWS - 1)]
        }
    }

    pub(super) fn table(speed_fp: i64) -> &'static Table {
        let speed = speed_fp as f64 / Oscillator::FRAC_UNIT as f64;
        let step = (speed.log2() * 3.0 - 0.1).ceil().clamp(0.0, (TABLES - 1) as f64);
        ALL[step as usize].get_or_init(|| Table::new(2f64.powf(-step / 3.0)))
    }

    #[inline(always)]
    pub(super) fn read(row: &[f32; POINTS], samples: &[i16; POINTS]) -> f32 {
        // Four sums side by side, so the compiler can use the processor's vector instructions.
        let mut sums = [0_f32; 4];
        for k in 0..POINTS / 4 {
            for lane in 0..4 {
                sums[lane] += row[k * 4 + lane] * samples[k * 4 + lane] as f32;
            }
        }
        (sums[0] + sums[1]) + (sums[2] + sums[3])
    }
}
