// joEdit: the SoundFont's own modulators (SoundFont 2.04, 8.2 and 9.5), which rustysynth skips. They are how a
// SoundFont says what a harder hit or a higher key changes: a soft piano note is darker, a harder horn opens up,
// quiet notes start slower. Only the ones that are settled when a note starts (velocity and key) are played; the
// ones a controller moves while a note sounds (breath, reverb send ...) are left out.

use std::io::Read;

use crate::binary_reader::BinaryReader;
use crate::error::SoundFontError;
use crate::generator_type::GeneratorType;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Modulator {
    source: u16,
    destination: u16,
    amount: i16,
    amount_source: u16,
    transform: u16,
}

/// Velocity to loudness, the default every instrument has unless it brings its own: 96 dB on a concave curve.
const VELOCITY_TO_ATTENUATION: Modulator = Modulator {
    source: 0x0502,
    destination: GeneratorType::INITIAL_ATTENUATION,
    amount: 960,
    amount_source: 0,
    transform: 0,
};

const CONTROLLER: u16 = 0x80;

impl Modulator {
    fn new<R: Read>(reader: &mut R) -> Result<Self, SoundFontError> {
        Ok(Self {
            source: BinaryReader::read_u16(reader)?,
            destination: BinaryReader::read_u16(reader)?,
            amount: BinaryReader::read_u16(reader)? as i16,
            amount_source: BinaryReader::read_u16(reader)?,
            transform: BinaryReader::read_u16(reader)?,
        })
    }

    pub(crate) fn read_from_chunk<R: Read>(
        reader: &mut R,
        size: usize,
    ) -> Result<Vec<Modulator>, SoundFontError> {
        let mut modulators = Vec::new();
        for _ in 0..size / 10 {
            modulators.push(Modulator::new(reader)?);
        }
        BinaryReader::discard_data(reader, size % 10)?;
        Ok(modulators)
    }

    // Modulators that differ only in their amount are the same one: the later replaces the earlier.
    fn same(&self, other: &Modulator) -> bool {
        (self.source, self.destination, self.amount_source, self.transform)
            == (other.source, other.destination, other.amount_source, other.transform)
    }

    fn put(self, list: &mut Vec<Modulator>) {
        match list.iter_mut().find(|m| m.same(&self)) {
            Some(before) => *before = self,
            None => list.push(self),
        }
    }

    fn merge(first: &[Modulator], global: &[Modulator], local: &[Modulator]) -> Vec<Modulator> {
        let mut list = first.to_vec();
        // Within one zone the first of two equal modulators counts; a zone's own replace the global zone's.
        for zone in [global, local] {
            for modulator in zone.iter().rev() {
                modulator.put(&mut list);
            }
        }
        list.retain(|m| m.amount != 0 && m.settled());
        list
    }

    /// An instrument zone's modulators: its own over the global zone's over the default.
    pub(crate) fn of_instrument(global: &[Modulator], local: &[Modulator]) -> Vec<Modulator> {
        Modulator::merge(&[VELOCITY_TO_ATTENUATION], global, local)
    }

    /// A preset zone's modulators, which add to the instrument's.
    pub(crate) fn of_preset(global: &[Modulator], local: &[Modulator]) -> Vec<Modulator> {
        Modulator::merge(&[], global, local)
    }

    // Settled when the note starts: moved by velocity and key only, and aimed at a generator.
    fn settled(&self) -> bool {
        let known = |source: u16, or_none: bool| {
            source & CONTROLLER == 0 && (matches!(source & 0x7f, 2 | 3) || (or_none && source & 0x7f == 0))
        };
        known(self.source, false)
            && known(self.amount_source, true)
            && (self.destination as usize) < GeneratorType::COUNT
    }

    /// What this modulator adds to its generator for a note.
    pub(crate) fn value(&self, key: i32, velocity: i32) -> f32 {
        let value = self.amount as f32
            * Modulator::curve(self.source, key, velocity)
            * Modulator::curve(self.amount_source, key, velocity);
        if self.transform == 2 {
            value.abs()
        } else {
            value
        }
    }

    pub(crate) fn destination(&self) -> usize {
        self.destination as usize
    }

    // A source on its curve: 0..1, or -1..1 when it is bipolar.
    fn curve(source: u16, key: i32, velocity: i32) -> f32 {
        let raw = match source & 0x7f {
            2 => velocity,
            3 => key,
            _ => return 1_f32, // no source: always fully on
        }
        .clamp(0, 127) as f32;
        let falling = source & 0x100 != 0;
        let bipolar = source & 0x200 != 0;
        // How far along the curve, 0..1 of 127 for the bent curves and of 128 for the straight one (as the
        // SoundFont specification draws them).
        let concave = |x: f32| {
            if x >= 1_f32 {
                1_f32
            } else {
                (-40_f32 / 96_f32 * (1_f32 - x).log10()).min(1_f32)
            }
        };
        let shape = |x: f32| match source >> 10 {
            1 => concave(x),
            2 => 1_f32 - concave(1_f32 - x),
            _ => x,
        };
        let along = match source >> 10 {
            0 => raw / 128_f32,
            3 => (raw >= 64_f32) as i32 as f32,
            _ => raw / 127_f32,
        };
        let along = if falling { 1_f32 - along } else { along };
        if !bipolar {
            shape(along)
        } else {
            let x = 2_f32 * along - 1_f32;
            shape(x.abs()).copysign(x)
        }
    }
}
