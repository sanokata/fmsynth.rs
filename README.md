# fmsynth

A sound-effect (SE) synthesis core using a YM3438 (OPN2) FM chip. **Framework-independent** — a pure Rust library with no dependency on Bevy or any other game engine.

It drives the cycle-accurate YM3438 emulation from [nuked-opn2-rs](https://github.com/sanokata/nuked-opn2-rs) one sample at a time, applying envelopes, pitch sweep, vibrato, tremolo, bitcrush, a short delay, and a noise layer to generate PCM.

- The patch types (`Patch` / `SoundEntry` / `PatchLibrary`, etc.) are serde types matching the `patches.ron` schema.
- `SynthEngine` works for both streaming (one sample per `advance`) and finite-buffer (`render_to_buffer`) use.
- Output is 16-bit interleaved stereo, with a declared sample rate of 48000 Hz.

## Using it as a library

By default only the synthesis core is pulled in, and the dependencies are just `serde` and `nuked-opn2-rs` (no heavy playback dependencies).

```toml
[dependencies]
fmsynth = { git = "https://github.com/sanokata/fmsynth" }
```

```rust
use fmsynth::{SynthEngine, PatchLibrary};

let lib: PatchLibrary = ron::from_str(&std::fs::read_to_string("patches.ron")?)?;
let entry = lib.get("jump").expect("SE 'jump' is not defined");
let pcm: Vec<i16> = SynthEngine::new().render_to_buffer(entry, 1000); // tail 1000ms
// Send `pcm` to any audio backend.
```

## Bundling the seplayer CLI

A CLI that reads `patches.ron` to play SEs, write WAV, and hot-reload is bundled via the `seplayer` feature. Only when this feature is enabled are `clap` / `rodio` / `hound` / `ron` pulled in.

```bash
# Install
cargo install fmsynth --features seplayer

# Run inside the repository
cargo run --features seplayer --bin seplayer -- jump
```

```bash
seplayer --list                                   # list defined SEs
seplayer jump                                      # play
seplayer metronome --patches path/to/patches.ron --repeat 3
seplayer jump --wav out.wav                        # write WAV
seplayer jump --watch                              # watch patches.ron and auto-play on save
```

## License

MIT OR Apache-2.0
