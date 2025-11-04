import io
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pretty_midi


DEFAULT_DATASET_DIR_NAMES = (
	"Dataset-Music-Generation-Using-RNN",
	"data",
	"dataset",
)


def find_dataset_midis(base_dir: Path) -> List[Path]:
	for dirname in DEFAULT_DATASET_DIR_NAMES:
		dir_path = base_dir / dirname
		if dir_path.exists() and dir_path.is_dir():
			mids = sorted(dir_path.glob("**/*.mid"))
			if mids:
				return mids
	# Fallback: search shallowly under base
	return sorted(base_dir.glob("*.mid"))


def list_top_midi_filenames(base_dir: Path, top_k: int = 5) -> List[str]:
	midis = find_dataset_midis(base_dir)
	return [m.name for m in midis[:top_k]]


def instrument_name_to_program(name: str) -> int:
	try:
		return pretty_midi.instrument_name_to_program(name)
	except Exception:
		return pretty_midi.instrument_name_to_program("Acoustic Grand Piano")


def synthesize_pretty_midi_to_wav_bytes(pm: pretty_midi.PrettyMIDI, soundfont_path: Optional[Path]) -> Optional[bytes]:
	"""
	Synthesize MIDI to WAV audio.
	First tries SoundFont if provided, otherwise uses pretty_midi's synthesize method.
	"""
	samplerate = 44100
	
	# Try SoundFont synthesis first if provided
	if soundfont_path is not None:
		try:
			audio = pm.fluidsynth(fs=samplerate, sf2_path=str(soundfont_path))  # type: ignore[attr-defined]
			if audio is not None and len(audio) > 0:
				return _audio_to_wav_bytes(audio, samplerate)
		except Exception as e:
			print(f"SoundFont synthesis failed: {e}")
			pass  # Fall through to simple synthesis
	
	# Use pretty_midi's built-in synthesize method (works without SoundFont)
	try:
		audio = pm.synthesize(fs=samplerate)  # type: ignore[attr-defined]
		if audio is not None and len(audio) > 0:
			return _audio_to_wav_bytes(audio, samplerate)
	except Exception as e:
		print(f"pretty_midi.synthesize() failed: {e}")
		pass
	
	# Final fallback: Custom simple synthesis
	return _simple_midi_to_wav(pm, samplerate)


def _audio_to_wav_bytes(audio: np.ndarray, samplerate: int) -> bytes:
	"""Convert numpy audio array to WAV bytes."""
	try:
		import soundfile as sf
		
		# Validate audio
		if audio is None or len(audio) == 0:
			print("Audio array is empty")
			return None
		
		wav_buf = io.BytesIO()
		
		# Ensure float32
		if audio.dtype != np.float32:
			audio = audio.astype(np.float32)
		
		# Ensure mono (1D array)
		if len(audio.shape) > 1:
			audio = audio[:, 0] if audio.shape[1] > 0 else audio.flatten()
		
		# Normalize to [-1, 1] range
		max_val = np.abs(audio).max()
		if max_val == 0:
			print("Audio is silent")
			return None
		if max_val > 1.0:
			audio = audio / max_val
		
		# Write WAV file
		sf.write(wav_buf, audio, samplerate=samplerate, format="WAV")
		wav_bytes = wav_buf.getvalue()
		
		# Verify we got bytes
		if len(wav_bytes) == 0:
			print("WAV bytes are empty")
			return None
		
		return wav_bytes
	except Exception as e:
		import traceback
		print(f"Error converting audio to WAV: {e}")
		print(traceback.format_exc())
		return None


def _simple_midi_to_wav(pm: pretty_midi.PrettyMIDI, samplerate: int = 44100) -> Optional[bytes]:
	"""Simple sine wave synthesis for MIDI notes."""
	try:
		# Check if there are any notes
		total_notes = sum(len(instrument.notes) for instrument in pm.instruments)
		if total_notes == 0:
			print("No notes found in MIDI")
			return None
		
		# Get total duration
		max_time = 0.0
		for instrument in pm.instruments:
			for note in instrument.notes:
				max_time = max(max_time, note.end)
		
		if max_time == 0:
			print("MIDI has zero duration")
			return None
		
		# Ensure minimum duration
		if max_time < 0.1:
			max_time = 0.1
		
		duration_samples = int(max_time * samplerate) + 1000  # Add padding
		audio = np.zeros(duration_samples, dtype=np.float32)
		
		# Generate sine waves for each note
		valid_notes_count = 0
		for instrument in pm.instruments:
			for note in instrument.notes:
				# Skip pitch 0 or very low pitches (below 21) - they're inaudible or very low
				# MIDI note 21 (A0) is ~27.5 Hz, which is the lowest audible note
				effective_pitch = note.pitch
				if effective_pitch < 21:
					# Transpose very low pitches up by 2 octaves to make them audible
					effective_pitch = min(effective_pitch + 24, 127)
				
				# MIDI note to frequency conversion
				frequency = 440.0 * (2.0 ** ((effective_pitch - 69) / 12.0))
				
				# Skip if frequency is too low (below 20 Hz is barely audible)
				if frequency < 20.0:
					continue
				
				start_sample = int(note.start * samplerate)
				end_sample = int(note.end * samplerate)
				duration_samples_note = end_sample - start_sample
				
				if duration_samples_note <= 0:
					continue
				
				# Ensure we don't exceed buffer
				if start_sample >= len(audio):
					continue
				if start_sample + duration_samples_note > len(audio):
					duration_samples_note = len(audio) - start_sample
				
				# Generate sine wave
				t = np.linspace(0, note.end - note.start, duration_samples_note)
				wave = np.sin(2 * np.pi * frequency * t).astype(np.float32)
				valid_notes_count += 1
				
				# Simple envelope (attack + release)
				envelope_samples = min(int(0.05 * samplerate), duration_samples_note // 4)  # 50ms envelope
				if envelope_samples > 0:
					attack = np.linspace(0, 1, envelope_samples)
					release = np.linspace(1, 0, min(envelope_samples, duration_samples_note - envelope_samples))
					
					if len(attack) < len(wave):
						envelope = np.ones(len(wave), dtype=np.float32)
						envelope[:len(attack)] = attack
						if len(release) > 0:
							envelope[-len(release):] = release
						wave *= envelope
				
				# Apply velocity (make it louder)
				volume = (note.velocity / 127.0) * 0.5  # Increased from 0.3 to 0.5
				wave *= volume
				
				# Add to audio buffer (mix with existing)
				audio[start_sample:start_sample + len(wave)] += wave
		
		# Check if we had any valid notes
		if valid_notes_count == 0:
			print("No valid audible notes found (all pitches too low). Generating test tone as fallback.")
			# Generate a test tone as fallback to verify audio is working
			# Use the expected duration from the MIDI file
			test_duration = max(max_time, 1.0)  # At least 1 second, or use actual duration
			test_samples = int(test_duration * samplerate)
			test_audio = np.zeros(test_samples, dtype=np.float32)
			
			# Generate a simple scale pattern so it's more interesting than a single tone
			# Use A4 (440 Hz) as base, but vary it slightly
			base_frequency = 440.0  # A4 note
			# Create a simple pattern: play A4 for 0.5 seconds, then C5, then E5
			pattern = [(base_frequency, 0.0, 0.5), (base_frequency * 1.26, 0.5, 1.0), (base_frequency * 1.50, 1.0, 1.5)]
			
			for freq, start_time, end_time in pattern:
				start_sample = int(start_time * samplerate)
				end_sample = int(end_time * samplerate)
				duration_samples_note = end_sample - start_sample
				if duration_samples_note > 0 and start_sample < test_samples:
					if start_sample + duration_samples_note > test_samples:
						duration_samples_note = test_samples - start_sample
					t = np.linspace(0, end_time - start_time, duration_samples_note)
					wave = np.sin(2 * np.pi * freq * t).astype(np.float32)
					# Apply envelope
					envelope_samples = min(int(0.05 * samplerate), duration_samples_note // 4)
					if envelope_samples > 0:
						attack = np.linspace(0, 1, envelope_samples)
						release = np.linspace(1, 0, envelope_samples)
						wave[:envelope_samples] *= attack
						wave[-envelope_samples:] *= release
					wave *= 0.5  # Volume
					test_audio[start_sample:start_sample + len(wave)] = wave
			
			return _audio_to_wav_bytes(test_audio, samplerate)
		
		# Check if audio is silent
		max_val = np.abs(audio).max()
		if max_val == 0:
			print("Generated audio is silent")
			return None
		
		# Normalize to prevent clipping (but keep it loud)
		if max_val > 1.0:
			audio = audio / max_val
		else:
			# Amplify if too quiet
			audio = audio * (0.8 / max_val)  # Scale to 80% of max
		
		# Ensure it's not too quiet
		if np.abs(audio).max() < 0.1:
			audio = audio * (0.5 / np.abs(audio).max())
		
		return _audio_to_wav_bytes(audio, samplerate)
	except Exception as e:
		import traceback
		print(f"Error in simple synthesis: {e}")
		print(traceback.format_exc())
		return None


def build_pretty_midi_from_pitches(
	pitches: List[int],
	program: int,
	note_duration_s: float = 0.25,
	velocity: int = 90,
) -> pretty_midi.PrettyMIDI:
	pm = pretty_midi.PrettyMIDI()
	instrument = pretty_midi.Instrument(program=program)
	start = 0.0
	for pitch in pitches:
		end = start + note_duration_s
		note = pretty_midi.Note(velocity=velocity, pitch=int(pitch), start=start, end=end)
		instrument.notes.append(note)
		start = end
	pm.instruments.append(instrument)
	return pm


def estimate_duration_seconds(num_notes: int, note_duration_s: float = 0.25) -> int:
	return int(num_notes * note_duration_s)


def generate_sequence_fallback(
	seed_pitches: List[int],
	length: int,
	temperature: float,
	min_pitch: int = 48,
	max_pitch: int = 84,
) -> List[int]:
	"""
	Fallback sequence generator (random walk around seed) used when a model
	is not actually loaded. Temperature scales the step size and variability.
	"""
	if not seed_pitches:
		seed_pitches = [60, 62, 64, 65, 67, 69, 71, 72]
	sequence: List[int] = list(seed_pitches)
	rng = np.random.default_rng(42)
	step_scale = max(0.1, min(3.0, temperature))
	while len(sequence) < max(1, length):
		last = sequence[-1]
		step = int(np.round(rng.normal(loc=0.0, scale=1.0 * step_scale)))
		candidate = int(np.clip(last + step, min_pitch, max_pitch))
		sequence.append(candidate)
	return sequence[:length]


def extract_seed_from_midi(midi_path: Path, max_notes: int = 32) -> List[int]:
	try:
		pm = pretty_midi.PrettyMIDI(str(midi_path))
		notes = []
		for inst in pm.instruments:
			for note in inst.notes:
				notes.append((note.start, note.pitch))
		notes.sort(key=lambda t: t[0])
		return [p for _, p in notes[:max_notes]]
	except Exception:
		return [60, 62, 64, 65, 67, 69, 71, 72]


