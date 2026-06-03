//! Sound-effect (SE) synthesis core driven by a YM3438 (nuked-opn2-rs) FM chip.
//! **Framework-independent** (does not depend on Bevy or any game engine).
//!
//! - The patch types ([`Patch`] / [`SoundEntry`] / [`PatchLibrary`] etc.) are serde
//!   types matching the `patches.ron` schema.
//! - [`SynthEngine`] drives the FM chip one sample at a time, applying envelopes,
//!   pitch sweep, vibrato, tremolo, bitcrush, a short delay, and a noise layer.
//!   It works for both streaming (one sample per `advance`) and finite-buffer
//!   ([`SynthEngine::render_to_buffer`]) use.
//! - Enabling the `seplayer` feature also builds a CLI binary
//!   (`src/bin/seplayer.rs`) that reads `patches.ron` to play SEs / write WAV.
//!
//! The chip's native rate is ~53267 Hz, but the output is declared as 48000 Hz
//! (pitch drops ~10% in exchange for avoiding device-side resample issues). Both
//! the playback and the WAV-writing sides use the same declared rate.

use nuked_opn2_rs::{Port, Ym3438};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Sample rate declared to rodio / the audio device.
pub const DECLARED_SAMPLE_RATE: u32 = 48_000;
/// YM3438 native rate ≈ 53267 Hz. Used to convert note/sweep durations (ms) into sample counts.
pub const CHIP_SAMPLE_RATE: u32 = 53_267;
const CYCLES_PER_SAMPLE: u32 = 24;
/// Post-stage attenuation (right shift) applied to the chip's accumulated output.
const ATTENUATION_SHIFT: u32 = 0;
/// Register re-write interval (in samples) for modulation (sweep / vibrato / tremolo).
/// ~0.67 ms @ 48k. Smaller makes the LFO smoother, but increases the settle clocks per
/// register write, slightly raising pitch on long notes. SEs are short, so 32 is fine in practice.
const MOD_UPDATE_INTERVAL: u32 = 32;
/// Number of FM channels on the YM3438 (ch 0-5).
const VOICE_COUNT: usize = 6;
/// Register offset of each slot. slots[i] (i=0..3) = OP1/OP3/OP2/OP4.
const SLOT_OFFSETS: [u8; 4] = [0, 4, 8, 12];
/// Maximum amplitude of the noise layer (i16 amplitude at level=255). Kept modest since it mixes with the FM output.
const NOISE_FULL_SCALE: f32 = 12_000.0;

#[inline]
fn samples_to_ms(samples: u32) -> u32 {
    ((samples as u64 * 1000) / CHIP_SAMPLE_RATE as u64) as u32
}

/// One point of a multi-segment envelope. A trait so `lerp_env` can handle PitchPoint / LevelPoint uniformly.
trait EnvPoint: Copy {
    type Value;
    fn time_ms(&self) -> u32;
    /// The point's own value (used to hold the endpoints outside the range).
    fn value(&self) -> Self::Value;
    /// The value of point a→b linearly interpolated by factor f (0..1).
    fn lerp(a: Self, b: Self, f: f32) -> Self::Value;
}

impl EnvPoint for PitchPoint {
    type Value = (u8, u16);
    fn time_ms(&self) -> u32 {
        self.time_ms
    }
    fn value(&self) -> (u8, u16) {
        (self.block, self.fnum)
    }
    fn lerp(a: Self, b: Self, f: f32) -> (u8, u16) {
        (lerp_u8(a.block, b.block, f), lerp_u16(a.fnum, b.fnum, f))
    }
}

impl EnvPoint for LevelPoint {
    type Value = u8;
    fn time_ms(&self) -> u32 {
        self.time_ms
    }
    fn value(&self) -> u8 {
        self.level
    }
    fn lerp(a: Self, b: Self, f: f32) -> u8 {
        lerp_u8(a.level, b.level, f)
    }
}

/// Linearly interpolates a multi-segment envelope at `t_ms`. Returns None if there are no points.
/// Before the first point holds the first value; at/after the last point holds the last value.
fn lerp_env<P: EnvPoint>(points: &[P], t_ms: u32) -> Option<P::Value> {
    let first = points.first()?;
    if t_ms <= first.time_ms() {
        return Some(first.value());
    }
    let last = points.last().unwrap();
    if t_ms >= last.time_ms() {
        return Some(last.value());
    }
    for w in points.windows(2) {
        let (a, b) = (w[0], w[1]);
        if t_ms >= a.time_ms() && t_ms <= b.time_ms() {
            let span = (b.time_ms() - a.time_ms()).max(1) as f32;
            let f = (t_ms - a.time_ms()) as f32 / span;
            return Some(P::lerp(a, b, f));
        }
    }
    Some(last.value())
}
/// Capacity (in frames) of the post-effect delay buffer. About 125 ms @ DECLARED_SAMPLE_RATE.
const DELAY_BUF_LEN: usize = 6000;

#[inline]
fn delay_samples_for(ms: u32) -> usize {
    let s = (DECLARED_SAMPLE_RATE as u64 * ms as u64) / 1000;
    (s as usize).min(DELAY_BUF_LEN - 1)
}

#[inline]
fn ms_to_samples(ms: u32) -> u32 {
    ((CHIP_SAMPLE_RATE as u64 * ms as u64) / 1000) as u32
}

/// bitcrush_bits → quantization step size. 0 (=step=1) is effectively a no-op.
/// `x & mask` is asymmetric for negatives (`-1 & -64 = -64`), producing DC-offset noise
/// near zero, so it is replaced with the symmetric truncation `(x / step) * step`.
#[inline]
fn bitcrush_step_for(bits: u8) -> i32 {
    if bits == 0 {
        1
    } else {
        1i32 << bits.min(15) as i32
    }
}

// ---------- Patch / SE types ----------

/// Parameters for one FM op (slot). The fields match the OPN2 register bit fields.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct SlotParams {
    pub dt: u8,
    pub multi: u8,
    pub tl: u8,
    pub ks: u8,
    pub ar: u8,
    pub am: bool,
    pub d1r: u8,
    pub d2r: u8,
    pub d1l: u8,
    pub rr: u8,
}

/// Tone definition for one FM channel.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Patch {
    /// Parameters for the 4 slots. `slots[i]` corresponds to OPN2 register offset `i*4`.
    /// The mapping to real ops is slot 0=OP1, 1=OP3, 2=OP2, 3=OP4 (OPN2 convention).
    pub slots: [SlotParams; 4],
    pub fb: u8,
    pub alg: u8,
    pub block: u8,
    pub fnum: u16,
    /// Raw value of the 0xB4 register (L/R pan, AMS, PMS). Usually 0xC0 = L+R only.
    pub pan_lfo: u8,
    /// Key-on duration (ms).
    pub note_duration_ms: u32,
}

/// Pitch sweep during a note. Starting from `patch.block` / `patch.fnum`, it linearly
/// interpolates to `end_block` / `end_fnum` over `duration_ms` milliseconds.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct PitchSweep {
    pub end_block: u8,
    pub end_fnum: u16,
    pub duration_ms: u32,
}

/// Vibrato (pitch modulation by a software LFO). A `rate_hz` sine wave swings fnum by
/// `±depth_fnum`. Ultra-fast rates beyond the chip's built-in LFO limit (~72Hz) can be specified.
/// When combined with sweep, it oscillates around the sweep's current pitch.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Vibrato {
    pub rate_hz: f32,
    /// fnum amplitude. fnum is 11-bit (0-2047), so 10–100 is a good range.
    pub depth_fnum: u16,
}

/// Tremolo (volume modulation by a software LFO). A `rate_hz` sine wave swings the carrier
/// operator's TL over `base..base+depth_tl` (larger TL means quieter).
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct Tremolo {
    pub rate_hz: f32,
    /// TL amplitude (0-127). Larger means deeper volume undulation.
    pub depth_tl: u8,
}

/// Pitch point of a multi-segment envelope. block/fnum at `time_ms`. Points are linearly interpolated.
/// Before the first point holds the first value; at/after the last point holds the last value.
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct PitchPoint {
    pub time_ms: u32,
    pub block: u8,
    pub fnum: u16,
}

/// Level point of a multi-segment envelope. Depending on use, `level` is either volume TL(0-127) or noise amplitude(0-255).
#[derive(Clone, Copy, Serialize, Deserialize)]
pub struct LevelPoint {
    pub time_ms: u32,
    pub level: u8,
}

/// One voice = a reservation of one FM channel. `channel` is 0-5 (others are ignored).
#[derive(Clone, Serialize, Deserialize)]
pub struct VoiceEntry {
    #[serde(default)]
    pub channel: u8,
    pub patch: Patch,
    #[serde(default)]
    pub sweep: Option<PitchSweep>,
    /// Vibrato (pitch LFO).
    #[serde(default)]
    pub vibrato: Option<Vibrato>,
    /// Tremolo (volume LFO).
    #[serde(default)]
    pub tremolo: Option<Tremolo>,
    /// Multi-segment pitch envelope (block/fnum). Takes priority over `sweep` when present.
    #[serde(default)]
    pub pitch_env: Vec<PitchPoint>,
    /// Multi-segment volume envelope (carrier TL). Larger value means quieter.
    #[serde(default)]
    pub volume_env: Vec<LevelPoint>,
}

/// Noise layer. Mixes deterministic white noise into the output, shaped by `env` (amplitude 0-255).
/// A short decaying env makes attack noise; a longer env makes percussion / sustained noise.
/// It also passes through post-effects such as bitcrush and delay.
#[derive(Clone, Serialize, Deserialize)]
pub struct NoiseLayer {
    pub env: Vec<LevelPoint>,
}

/// One SE = multiple voices + post-effect settings.
#[derive(Clone, Serialize, Deserialize)]
pub struct SoundEntry {
    /// Voices that sound simultaneously. Each voice is expected to use a different FM channel.
    pub voices: Vec<VoiceEntry>,
    /// Bitcrush amount (0=off, 1-15=zero the lowest N bits to reduce bit depth).
    /// e.g. 4 → 12-bit, 8 → 8-bit (NES-like).
    #[serde(default)]
    pub bitcrush_bits: u8,
    /// Short delay time (ms). 0=off. Around 1-100ms is expected (slapback-style thickness).
    #[serde(default)]
    pub delay_ms: u32,
    /// Delay wet mix ratio (0-255, 128 ≈ 50%). 0=off.
    #[serde(default)]
    pub delay_wet: u8,
    /// Feedback amount (0-255). 0=single reflection only; higher values stack echoes.
    #[serde(default)]
    pub delay_feedback: u8,
    /// Noise layer (percussion / attack noise). Layered on top of the FM voices.
    #[serde(default)]
    pub noise: Option<NoiseLayer>,
}

/// SE library (name → SE). Matches the top level of `patches.ron`.
///
/// Tone names are not fixed; they are defined freely on the RON side. The RON is a
/// name→SE map literal (`{ "jump": (...), "wall_hit": (...) }`). **To add an SE**, just
/// add an entry to the RON; no change is needed here. The caller looks things up by
/// string name with `get`. An undefined name returns `None` (the caller plays silence).
#[derive(Clone, Serialize, Deserialize, Default)]
#[serde(transparent)]
pub struct PatchLibrary(pub BTreeMap<String, SoundEntry>);

impl PatchLibrary {
    /// Looks up a definition by SE name. Returns `None` if undefined.
    pub fn get(&self, name: &str) -> Option<&SoundEntry> {
        self.0.get(name)
    }

    /// List of defined SE names (sorted by name).
    pub fn defined_names(&self) -> Vec<&str> {
        self.0.keys().map(String::as_str).collect()
    }
}

// ---------- Synthesis engine ----------

struct SweepState {
    start_block: u8,
    start_fnum: u16,
    end_block: u8,
    end_fnum: u16,
    /// Interpolation length (in samples). Progress is measured by VoiceState.samples_elapsed.
    duration: u32,
}

#[derive(Default)]
struct VoiceState {
    note_remaining: u32,
    sweep: Option<SweepState>,
    vibrato: Option<Vibrato>,
    tremolo: Option<Tremolo>,
    /// Multi-segment pitch envelope (takes priority over sweep when present).
    pitch_env: Vec<PitchPoint>,
    /// Multi-segment volume envelope (overrides carrier TL over time).
    volume_env: Vec<LevelPoint>,
    /// Base pitch for modulation (sweep overwrites this over time).
    base_block: u8,
    base_fnum: u16,
    /// (register offset, patch default TL) of the carrier slots targeted by volume modulation.
    carriers: Vec<(u8, u8)>,
    /// Samples elapsed since key-on (used for LFO phase and sweep progress).
    samples_elapsed: u32,
    /// Samples until the next modulation update.
    next_update_in: u32,
}

impl VoiceState {
    /// Whether it has any modulation (sweep/vibrato/tremolo/envelope).
    fn has_modulation(&self) -> bool {
        self.sweep.is_some()
            || self.vibrato.is_some()
            || self.tremolo.is_some()
            || !self.pitch_env.is_empty()
            || !self.volume_env.is_empty()
    }

    /// Resolves the current modulated pitch `(pitch_dirty, block, fnum)`.
    /// Priority is pitch_env > sweep > base, with vibrato added on top.
    /// When the sweep completes, its final value is baked into base and the sweep is cleared.
    fn resolve_pitch(&mut self, t_ms: u32, t_sec: f32) -> (bool, u8, u16) {
        use std::f32::consts::TAU;
        let (mut block, mut fnum) = (self.base_block, self.base_fnum);
        let mut dirty = false;
        if !self.pitch_env.is_empty() {
            if let Some((b, f)) = lerp_env(&self.pitch_env, t_ms) {
                block = b;
                fnum = f;
                dirty = true;
            }
        } else if let Some(sw) = self.sweep.as_ref() {
            let prog = self.samples_elapsed.min(sw.duration) as f32 / sw.duration as f32;
            block = lerp_u8(sw.start_block, sw.end_block, prog);
            fnum = lerp_u16(sw.start_fnum, sw.end_fnum, prog);
            dirty = true;
            if self.samples_elapsed >= sw.duration {
                self.base_block = block;
                self.base_fnum = fnum;
                self.sweep = None;
            }
        }
        if let Some(v) = self.vibrato.as_ref() {
            let off = (v.depth_fnum as f32 * (TAU * t_sec * v.rate_hz).sin()).round() as i32;
            fnum = (fnum as i32 + off).clamp(0, 2047) as u16;
            dirty = true;
        }
        (dirty, block, fnum)
    }

    /// The list of TLs to write to the carrier slots. volume_env is the base (patch default TL if absent),
    /// and tremolo adds undulation on top. Empty if there are no carriers.
    fn resolve_carrier_tls(&self, t_ms: u32, t_sec: f32) -> Vec<(u8, u8)> {
        use std::f32::consts::TAU;
        if self.carriers.is_empty() {
            return Vec::new();
        }
        let env_tl = if self.volume_env.is_empty() {
            None
        } else {
            lerp_env(&self.volume_env, t_ms)
        };
        let trem_off = self
            .tremolo
            .as_ref()
            .map(|tr| tr.depth_tl as f32 * (0.5 + 0.5 * (TAU * t_sec * tr.rate_hz).sin()))
            .unwrap_or(0.0);
        self.carriers
            .iter()
            .map(|&(off, base_tl)| {
                let base = env_tl.unwrap_or(base_tl) as f32;
                (off, (base + trem_off).round().clamp(0.0, 127.0) as u8)
            })
            .collect()
    }
}

/// FM chip + sounding state + post-effects. Advanced one sample at a time.
pub struct SynthEngine {
    chip: Ym3438,
    pending_active: bool,
    voices: [VoiceState; VOICE_COUNT],
    bitcrush_step: i32,
    delay_buf_l: Vec<i16>,
    delay_buf_r: Vec<i16>,
    delay_write_idx: usize,
    delay_samples: usize,
    delay_wet: u8,
    delay_feedback: u8,
    /// Amplitude envelope of the noise layer (disabled if empty).
    noise_env: Vec<LevelPoint>,
    /// Samples elapsed for the noise layer.
    noise_elapsed: u32,
    /// xorshift state for the deterministic white noise.
    noise_rng: u32,
}

impl Default for SynthEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl SynthEngine {
    pub fn new() -> Self {
        let mut chip = Ym3438::default();
        chip.reset();
        Self {
            chip,
            pending_active: false,
            voices: Default::default(),
            bitcrush_step: 1,
            delay_buf_l: vec![0; DELAY_BUF_LEN],
            delay_buf_r: vec![0; DELAY_BUF_LEN],
            delay_write_idx: 0,
            delay_samples: 0,
            delay_wet: 0,
            delay_feedback: 0,
            noise_env: Vec::new(),
            noise_elapsed: 0,
            noise_rng: 0x1234_5678,
        }
    }

    /// Starts sounding an SE (key-on for each voice). Also updates the post-effect settings.
    pub fn play(&mut self, entry: &SoundEntry) {
        self.bitcrush_step = bitcrush_step_for(entry.bitcrush_bits);
        self.delay_samples = delay_samples_for(entry.delay_ms);
        self.delay_wet = entry.delay_wet;
        self.delay_feedback = entry.delay_feedback;
        // Noise layer
        self.noise_env = entry
            .noise
            .as_ref()
            .map(|n| n.env.clone())
            .unwrap_or_default();
        self.noise_elapsed = 0;
        self.noise_rng = 0x1234_5678;
        for voice in &entry.voices {
            let ch = voice.channel as usize;
            if ch >= VOICE_COUNT {
                continue;
            }
            write_patch(&mut self.chip, voice.channel, &voice.patch);
            // Retrigger: key-off once → key-on
            key_off_channel(&mut self.chip, voice.channel);
            key_on_all_slots(&mut self.chip, voice.channel);
            // If there is tremolo or a volume_env, reserve the target carrier slots.
            let carriers = if voice.tremolo.is_some() || !voice.volume_env.is_empty() {
                carrier_slot_indices(voice.patch.alg)
                    .iter()
                    .map(|&i| (SLOT_OFFSETS[i], voice.patch.slots[i].tl & 0x7F))
                    .collect()
            } else {
                Vec::new()
            };
            self.voices[ch] = VoiceState {
                note_remaining: ms_to_samples(voice.patch.note_duration_ms),
                sweep: voice.sweep.map(|s| SweepState {
                    start_block: voice.patch.block,
                    start_fnum: voice.patch.fnum,
                    end_block: s.end_block,
                    end_fnum: s.end_fnum,
                    duration: ms_to_samples(s.duration_ms).max(1),
                }),
                vibrato: voice.vibrato,
                tremolo: voice.tremolo,
                pitch_env: voice.pitch_env.clone(),
                volume_env: voice.volume_env.clone(),
                base_block: voice.patch.block,
                base_fnum: voice.patch.fnum,
                carriers,
                samples_elapsed: 0,
                next_update_in: MOD_UPDATE_INTERVAL,
            };
        }
        self.pending_active = true;
    }

    /// Advances one sample and returns a stereo `[L, R]` (i16).
    pub fn advance(&mut self) -> [i16; 2] {
        self.tick_envelope();
        self.tick_modulation();
        self.render_sample()
    }

    /// Sounds `entry` and returns interleaved stereo PCM (i16) for the note duration plus
    /// `tail_ms` (for release/delay reverb). For one-shot playback / WAV writing.
    pub fn render_to_buffer(&mut self, entry: &SoundEntry, tail_ms: u32) -> Vec<i16> {
        self.play(entry);
        let mut max_ms = entry
            .voices
            .iter()
            .map(|v| v.patch.note_duration_ms + v.sweep.map_or(0, |s| s.duration_ms))
            .max()
            .unwrap_or(0);
        // The noise layer sounds independently of the note, so its env end is also considered.
        if let Some(noise) = &entry.noise
            && let Some(last) = noise.env.last()
        {
            max_ms = max_ms.max(last.time_ms);
        }
        let n = ms_to_samples(max_ms + tail_ms) as usize;
        let mut out = Vec::with_capacity(n * 2);
        for _ in 0..n {
            let [l, r] = self.advance();
            out.push(l);
            out.push(r);
        }
        out
    }

    fn tick_envelope(&mut self) {
        for ch in 0..VOICE_COUNT {
            let voice = &mut self.voices[ch];
            if voice.note_remaining > 0 {
                voice.note_remaining -= 1;
                if voice.note_remaining == 0 {
                    key_off_channel(&mut self.chip, ch as u8);
                }
            }
        }
    }

    /// Applies sweep / vibrato / tremolo / multi-segment envelopes every `MOD_UPDATE_INTERVAL`.
    /// Pitch resolution (`resolve_pitch`) and volume resolution (`resolve_carrier_tls`) are done
    /// in the voice-borrow phase, then written to the chip.
    fn tick_modulation(&mut self) {
        for ch in 0..VOICE_COUNT {
            // Phase 1: advance state borrowing only the voice, and decide the values to write.
            let writes = {
                let voice = &mut self.voices[ch];
                if !voice.has_modulation() {
                    continue;
                }
                voice.samples_elapsed = voice.samples_elapsed.wrapping_add(1);
                if voice.next_update_in > 0 {
                    voice.next_update_in -= 1;
                    continue;
                }
                voice.next_update_in = MOD_UPDATE_INTERVAL;
                let t_sec = voice.samples_elapsed as f32 / DECLARED_SAMPLE_RATE as f32;
                let t_ms = samples_to_ms(voice.samples_elapsed);
                let (pitch_dirty, block, fnum) = voice.resolve_pitch(t_ms, t_sec);
                let vol_writes = voice.resolve_carrier_tls(t_ms, t_sec);
                (pitch_dirty, block, fnum, vol_writes)
            };
            // Phase 2: write to the chip (no voice borrow).
            let (pitch_dirty, block, fnum, vol_writes) = writes;
            if pitch_dirty {
                write_freq(&mut self.chip, ch as u8, block, fnum);
            }
            for (off, tl) in vol_writes {
                write_reg_ch(&mut self.chip, ch as u8, 0x40 + off, tl);
            }
        }
    }

    fn render_sample(&mut self) -> [i16; 2] {
        let mut buf = [0i16; 2];
        let mut l_acc: i32 = 0;
        let mut r_acc: i32 = 0;
        for _ in 0..CYCLES_PER_SAMPLE {
            self.chip.clock(&mut buf);
            l_acc += buf[0] as i32;
            r_acc += buf[1] as i32;
        }
        let mut l = (l_acc >> ATTENUATION_SHIFT).clamp(i16::MIN as i32, i16::MAX as i32);
        let mut r = (r_acc >> ATTENUATION_SHIFT).clamp(i16::MIN as i32, i16::MAX as i32);

        // Noise layer: mixes deterministic white noise scaled by the env amplitude (mono). Also passes through delay/bitcrush.
        if !self.noise_env.is_empty() {
            self.noise_elapsed = self.noise_elapsed.wrapping_add(1);
            let level = lerp_env(&self.noise_env, samples_to_ms(self.noise_elapsed)).unwrap_or(0);
            if level > 0 {
                // xorshift32 → [-1.0, 1.0)
                let mut x = self.noise_rng;
                x ^= x << 13;
                x ^= x >> 17;
                x ^= x << 5;
                self.noise_rng = x;
                let white = (x as f32 / u32::MAX as f32) * 2.0 - 1.0;
                let n = (white * (level as f32 / 255.0) * NOISE_FULL_SCALE) as i32;
                l = (l + n).clamp(i16::MIN as i32, i16::MAX as i32);
                r = (r + n).clamp(i16::MIN as i32, i16::MAX as i32);
            }
        }

        let (l_mixed, r_mixed) = if self.delay_samples > 0 {
            let read_idx =
                (self.delay_write_idx + DELAY_BUF_LEN - self.delay_samples) % DELAY_BUF_LEN;
            let dl = self.delay_buf_l[read_idx] as i32;
            let dr = self.delay_buf_r[read_idx] as i32;
            let wet = self.delay_wet as i32;
            let fb = self.delay_feedback as i32;
            let store_l = (l + dl * fb / 255).clamp(i16::MIN as i32, i16::MAX as i32);
            let store_r = (r + dr * fb / 255).clamp(i16::MIN as i32, i16::MAX as i32);
            self.delay_buf_l[self.delay_write_idx] = store_l as i16;
            self.delay_buf_r[self.delay_write_idx] = store_r as i16;
            self.delay_write_idx = (self.delay_write_idx + 1) % DELAY_BUF_LEN;
            let out_l = (l + dl * wet / 255).clamp(i16::MIN as i32, i16::MAX as i32);
            let out_r = (r + dr * wet / 255).clamp(i16::MIN as i32, i16::MAX as i32);
            (out_l, out_r)
        } else {
            (l, r)
        };

        let step = self.bitcrush_step;
        [
            ((l_mixed / step) * step) as i16,
            ((r_mixed / step) * step) as i16,
        ]
    }
}

// ---------- Register-write helpers ----------

fn write_reg_ch(chip: &mut Ym3438, channel: u8, addr: u8, data: u8) {
    let (port_addr, port_data) = if channel < 3 {
        (Port::Addr0, Port::Data0)
    } else {
        (Port::Addr1, Port::Data1)
    };
    let ch_in_bank = channel % 3;
    chip.write(port_addr, addr + ch_in_bank);
    settle(chip, 3);
    chip.write(port_data, data);
    settle(chip, 24);
}

#[inline]
fn keyon_channel_id(channel: u8) -> u8 {
    if channel < 3 {
        channel
    } else {
        channel + 1
    }
}

fn write_keyon(chip: &mut Ym3438, data: u8) {
    chip.write(Port::Addr0, 0x28);
    settle(chip, 3);
    chip.write(Port::Data0, data);
    settle(chip, 24);
}

fn key_off_channel(chip: &mut Ym3438, channel: u8) {
    write_keyon(chip, keyon_channel_id(channel));
}

fn key_on_all_slots(chip: &mut Ym3438, channel: u8) {
    write_keyon(chip, 0xF0 | keyon_channel_id(channel));
}

fn settle(chip: &mut Ym3438, n: usize) {
    let mut scratch = [0i16; 2];
    for _ in 0..n {
        chip.clock(&mut scratch);
    }
}

fn write_freq(chip: &mut Ym3438, channel: u8, block: u8, fnum: u16) {
    let msb = ((block & 0x07) << 3) | (((fnum >> 8) & 0x07) as u8);
    let lsb = (fnum & 0xFF) as u8;
    write_reg_ch(chip, channel, 0xA4, msb);
    write_reg_ch(chip, channel, 0xA0, lsb);
}

/// The slot index of the "carrier (output) operator" for each OPN2 algorithm.
/// slots[]: 0=OP1, 1=OP3, 2=OP2, 3=OP4. Tremolo swings the TL of the slots listed here.
fn carrier_slot_indices(alg: u8) -> &'static [usize] {
    match alg & 0x07 {
        0 | 1 | 2 | 3 => &[3],     // OP4 only
        4 => &[2, 3],              // OP2, OP4
        5 | 6 => &[1, 2, 3],       // OP2, OP3, OP4
        _ => &[0, 1, 2, 3],        // alg 7: all ops
    }
}

fn write_patch(chip: &mut Ym3438, channel: u8, patch: &Patch) {
    for (slot_idx, slot) in patch.slots.iter().enumerate() {
        let off = SLOT_OFFSETS[slot_idx];
        write_reg_ch(
            chip,
            channel,
            0x30 + off,
            ((slot.dt & 0x07) << 4) | (slot.multi & 0x0F),
        );
        write_reg_ch(chip, channel, 0x40 + off, slot.tl & 0x7F);
        write_reg_ch(
            chip,
            channel,
            0x50 + off,
            ((slot.ks & 0x03) << 6) | (slot.ar & 0x1F),
        );
        write_reg_ch(
            chip,
            channel,
            0x60 + off,
            ((slot.am as u8) << 7) | (slot.d1r & 0x1F),
        );
        write_reg_ch(chip, channel, 0x70 + off, slot.d2r & 0x1F);
        write_reg_ch(
            chip,
            channel,
            0x80 + off,
            ((slot.d1l & 0x0F) << 4) | (slot.rr & 0x0F),
        );
    }
    write_freq(chip, channel, patch.block, patch.fnum);
    write_reg_ch(
        chip,
        channel,
        0xB0,
        ((patch.fb & 0x07) << 3) | (patch.alg & 0x07),
    );
    write_reg_ch(chip, channel, 0xB4, patch.pan_lfo);
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let af = a as f32;
    let bf = b as f32;
    (af + (bf - af) * t).round().clamp(0.0, 255.0) as u8
}

fn lerp_u16(a: u16, b: u16, t: f32) -> u16 {
    let af = a as f32;
    let bf = b as f32;
    (af + (bf - af) * t).round().clamp(0.0, 65535.0) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_library_get_and_names() {
        let mut entries = BTreeMap::new();
        entries.insert(
            "jump".to_string(),
            SoundEntry {
                voices: vec![],
                bitcrush_bits: 0,
                delay_ms: 0,
                delay_wet: 0,
                delay_feedback: 0,
                noise: None,
            },
        );
        let lib = PatchLibrary(entries);
        assert!(lib.get("jump").is_some());
        assert!(lib.get("landing").is_none());
        assert!(lib.get("unknown").is_none());
        assert_eq!(lib.defined_names(), vec!["jump"]);
    }

    #[test]
    fn render_to_buffer_produces_interleaved_stereo() {
        let entry = SoundEntry {
            voices: vec![VoiceEntry {
                channel: 0,
                patch: Patch {
                    slots: [SlotParams {
                        dt: 0,
                        multi: 1,
                        tl: 0,
                        ks: 0,
                        ar: 31,
                        am: false,
                        d1r: 0,
                        d2r: 0,
                        d1l: 0,
                        rr: 15,
                    }; 4],
                    fb: 0,
                    alg: 7,
                    block: 4,
                    fnum: 1000,
                    pan_lfo: 0xC0,
                    note_duration_ms: 50,
                },
                sweep: None,
                vibrato: None,
                tremolo: None,
                pitch_env: vec![],
                volume_env: vec![],
            }],
            bitcrush_bits: 0,
            delay_ms: 0,
            delay_wet: 0,
            delay_feedback: 0,
            noise: None,
        };
        let mut engine = SynthEngine::new();
        let buf = engine.render_to_buffer(&entry, 50);
        // (50ms note + 50ms tail) worth of stereo samples. Even length (L,R pairs).
        assert!(buf.len() > 0);
        assert_eq!(buf.len() % 2, 0);
    }

    #[test]
    fn carrier_slots_match_algorithm() {
        assert_eq!(carrier_slot_indices(0), &[3]);
        assert_eq!(carrier_slot_indices(4), &[2, 3]);
        assert_eq!(carrier_slot_indices(7), &[0, 1, 2, 3]);
    }

    #[test]
    fn level_env_lerps_and_holds_endpoints() {
        let pts = vec![
            LevelPoint { time_ms: 0, level: 0 },
            LevelPoint { time_ms: 100, level: 100 },
        ];
        assert_eq!(lerp_env(&pts, 0), Some(0));
        assert_eq!(lerp_env(&pts, 50), Some(50));
        assert_eq!(lerp_env(&pts, 200), Some(100)); // outside the range holds the endpoint
        assert_eq!(lerp_env::<LevelPoint>(&[], 0), None);
    }

    #[test]
    fn pitch_env_lerps() {
        let pts = vec![
            PitchPoint { time_ms: 0, block: 4, fnum: 1000 },
            PitchPoint { time_ms: 100, block: 4, fnum: 1100 },
        ];
        assert_eq!(lerp_env(&pts, 50), Some((4, 1050)));
        assert_eq!(lerp_env(&pts, 999), Some((4, 1100)));
    }

    #[test]
    fn render_with_envelopes_and_noise_is_audible() {
        let slot = SlotParams {
            dt: 0, multi: 1, tl: 10, ks: 0, ar: 31, am: false, d1r: 0, d2r: 0, d1l: 0, rr: 8,
        };
        let entry = SoundEntry {
            voices: vec![VoiceEntry {
                channel: 0,
                patch: Patch {
                    slots: [slot; 4],
                    fb: 0,
                    alg: 4,
                    block: 4,
                    fnum: 1000,
                    pan_lfo: 0xC0,
                    note_duration_ms: 80,
                },
                sweep: None,
                vibrato: None,
                tremolo: None,
                pitch_env: vec![
                    PitchPoint { time_ms: 0, block: 5, fnum: 1400 },
                    PitchPoint { time_ms: 80, block: 4, fnum: 900 },
                ],
                volume_env: vec![
                    LevelPoint { time_ms: 0, level: 0 },
                    LevelPoint { time_ms: 80, level: 100 },
                ],
            }],
            bitcrush_bits: 0,
            delay_ms: 0,
            delay_wet: 0,
            delay_feedback: 0,
            noise: Some(NoiseLayer {
                env: vec![
                    LevelPoint { time_ms: 0, level: 200 },
                    LevelPoint { time_ms: 30, level: 0 },
                ],
            }),
        };
        let mut engine = SynthEngine::new();
        let buf = engine.render_to_buffer(&entry, 50);
        assert!(buf.len() > 0);
        // Noise + tone sound, so it is not silent.
        assert!(buf.iter().any(|&s| s != 0));
    }

    #[test]
    fn render_with_vibrato_and_tremolo_runs() {
        // Even with vibrato + tremolo it sounds and can generate PCM (does not crash).
        let slot = SlotParams {
            dt: 0, multi: 1, tl: 16, ks: 0, ar: 31, am: false, d1r: 0, d2r: 0, d1l: 0, rr: 8,
        };
        let entry = SoundEntry {
            voices: vec![VoiceEntry {
                channel: 0,
                patch: Patch {
                    slots: [slot; 4],
                    fb: 0,
                    alg: 4,
                    block: 4,
                    fnum: 1000,
                    pan_lfo: 0xC0,
                    note_duration_ms: 100,
                },
                sweep: None,
                vibrato: Some(Vibrato { rate_hz: 120.0, depth_fnum: 40 }),
                tremolo: Some(Tremolo { rate_hz: 90.0, depth_tl: 30 }),
                pitch_env: vec![],
                volume_env: vec![],
            }],
            bitcrush_bits: 0,
            delay_ms: 0,
            delay_wet: 0,
            delay_feedback: 0,
            noise: None,
        };
        let mut engine = SynthEngine::new();
        let buf = engine.render_to_buffer(&entry, 50);
        assert!(buf.len() > 0);
        assert_eq!(buf.len() % 2, 0);
    }
}
