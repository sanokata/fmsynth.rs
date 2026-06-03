//! SE check tool. Reads `patches.ron`; given an SE name, plays that sound.
//! It uses the synthesis core (the `fmsynth` library itself), so the sound heard here
//! matches other consumers (games, etc.). You can run an edit → play loop on patches
//! without launching the app.
//!
//! Built only with `fmsynth`'s `seplayer` feature:
//!   cargo run --features seplayer --bin seplayer -- jump
//!   cargo install fmsynth --features seplayer   # install seplayer
//!
//! Examples:
//!   seplayer jump
//!   seplayer --list
//!   seplayer metronome --patches path/to/patches.ron --repeat 3
//!   seplayer jump --wav out.wav          # write WAV
//!   seplayer jump --watch                # watch patches.ron and auto-play on save

use clap::Parser;
use fmsynth::{DECLARED_SAMPLE_RATE, PatchLibrary, SynthEngine};
use rodio::buffer::SamplesBuffer;
use rodio::{OutputStream, Sink};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

#[derive(Parser)]
#[command(name = "seplayer", about = "A check tool that plays SEs from patches.ron")]
struct Cli {
    /// SE name to play (e.g. jump / landing / wall_hit / ui_select / metronome).
    /// If omitted, lists the defined SE names.
    name: Option<String>,
    /// Path to patches.ron.
    #[arg(long, default_value = "patches.ron")]
    patches: PathBuf,
    /// List the defined SE names and exit.
    #[arg(long)]
    list: bool,
    /// Extra reverb (release/delay) length (ms) rendered after the note ends.
    #[arg(long, default_value = "1000")]
    tail: u32,
    /// Play repeatedly the given number of times (for A/B comparison).
    #[arg(long, default_value = "1")]
    repeat: u32,
    /// Write to a WAV file instead of playing (16-bit stereo 48kHz).
    #[arg(long)]
    wav: Option<PathBuf>,
    /// Watch patches.ron for saves and re-render & auto-play on every change
    /// (Ctrl+C to quit). Handy for running a patch-editing loop.
    #[arg(long)]
    watch: bool,
}

fn main() {
    if let Err(e) = run(Cli::parse()) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run(cli: Cli) -> Result<(), String> {
    let lib = load_library(&cli.patches)?;

    if cli.list || cli.name.is_none() {
        print_list(&lib);
        return Ok(());
    }
    let name = cli.name.clone().unwrap();

    // Render once to validate (silence / undefined is rejected here).
    let pcm = render_named(&lib, &name, cli.tail)?;

    // --wav: write out and exit.
    if let Some(path) = &cli.wav {
        write_wav(path, &pcm)?;
        println!("[WAV] wrote {} ({} samples)", path.display(), pcm.len() / 2);
        return Ok(());
    }

    let (_stream, handle) = OutputStream::try_default()
        .map_err(|e| format!("cannot open an audio output device: {e}"))?;
    let sink = Sink::try_new(&handle).map_err(|e| format!("failed to create the playback sink: {e}"))?;

    play(&sink, &pcm, cli.repeat, &name);

    // --watch: watch patches.ron's mtime and play on change.
    if cli.watch {
        println!("[watch] watching {} (Ctrl+C to quit)", cli.patches.display());
        let mut last = mtime(&cli.patches);
        loop {
            std::thread::sleep(Duration::from_millis(200));
            let cur = mtime(&cli.patches);
            if cur == last {
                continue;
            }
            last = cur;
            match load_library(&cli.patches).and_then(|lib| render_named(&lib, &name, cli.tail)) {
                Ok(pcm) => {
                    println!("[watch] change detected → playing '{name}'");
                    play(&sink, &pcm, cli.repeat, &name);
                }
                Err(e) => eprintln!("[watch] reload error: {e}"),
            }
        }
    }
    Ok(())
}

fn load_library(path: &Path) -> Result<PatchLibrary, String> {
    let text =
        std::fs::read_to_string(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    ron::from_str(&text).map_err(|e| format!("failed to parse patches.ron: {e}"))
}

/// Renders the given SE and returns PCM (i16 interleaved stereo).
fn render_named(lib: &PatchLibrary, name: &str, tail_ms: u32) -> Result<Vec<i16>, String> {
    let Some(entry) = lib.get(name) else {
        return Err(format!(
            "SE '{name}' not found. Defined: {:?}",
            lib.defined_names()
        ));
    };
    let pcm = SynthEngine::new().render_to_buffer(entry, tail_ms);
    if pcm.is_empty() {
        return Err(format!("SE '{name}' has no voices (silent)"));
    }
    Ok(pcm)
}

fn play(sink: &Sink, pcm: &[i16], repeat: u32, name: &str) {
    let repeat = repeat.max(1);
    for _ in 0..repeat {
        // i16 interleaved stereo. Played at DECLARED_SAMPLE_RATE (same conditions as other consumers).
        sink.append(SamplesBuffer::new(2, DECLARED_SAMPLE_RATE, pcm.to_vec()));
    }
    println!("[play] '{name}' x{repeat} ({} samples/each)", pcm.len() / 2);
    sink.sleep_until_end();
}

fn write_wav(path: &Path, pcm: &[i16]) -> Result<(), String> {
    let spec = hound::WavSpec {
        channels: 2,
        sample_rate: DECLARED_SAMPLE_RATE,
        bits_per_sample: 16,
        sample_format: hound::SampleFormat::Int,
    };
    let mut writer =
        hound::WavWriter::create(path, spec).map_err(|e| format!("failed to create WAV: {e}"))?;
    for &s in pcm {
        writer.write_sample(s).map_err(|e| format!("failed to write WAV: {e}"))?;
    }
    writer.finalize().map_err(|e| format!("failed to finalize WAV: {e}"))
}

fn mtime(path: &Path) -> Option<SystemTime> {
    std::fs::metadata(path).and_then(|m| m.modified()).ok()
}

fn print_list(lib: &PatchLibrary) {
    let names = lib.defined_names();
    if names.is_empty() {
        println!("SE list (patches.ron): none defined");
        return;
    }
    println!("SE list (patches.ron):");
    for name in names {
        println!("  {name}");
    }
}
