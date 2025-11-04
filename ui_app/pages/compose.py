from __future__ import annotations

import io
import tempfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd
import plotly.express as px
import pretty_midi
import streamlit as st
import tensorflow as tf

from ui_app.model_training import (
	KEY_ORDER,
	SEQ_LENGTH,
	VOCAB_SIZE,
	extract_seed_notes_for_model,
	generate_music,
	load_model,
	midi_to_notes,
	notes_to_midi,
)
from ui_app.utils import (
	build_pretty_midi_from_pitches,
	estimate_duration_seconds,
	extract_seed_from_midi,
	find_dataset_midis,
	generate_sequence_fallback,
	instrument_name_to_program,
	list_top_midi_filenames,
	synthesize_pretty_midi_to_wav_bytes,
)


INSTRUMENT_OPTIONS = [
	"Acoustic Grand Piano",
	"Electric Guitar (jazz)",
	"Electric Guitar (clean)",
	"Electric Guitar (muted)",
	"Synth Lead",
	"Violin",
	"Cello",
	"Acoustic Bass",
]


def _sidebar_controls(base_path: Path) -> dict:
	st.sidebar.markdown("<div class='block-title'>Model & Data</div>", unsafe_allow_html=True)
	model_file = st.sidebar.file_uploader(
		"Load pre-trained model (e.g., model.h5)", type=["h5", "hdf5", "keras"], accept_multiple_files=False
	)
	sf2_file = st.sidebar.file_uploader(
		"Optional SoundFont (.sf2) for audio preview",
		type=["sf2"],
		accept_multiple_files=False,
		help="Needed to synthesize WAV preview in-app. Otherwise, download MIDI.",
	)

	st.sidebar.markdown("<div class='block-title'>Creativity Controls</div>", unsafe_allow_html=True)
	temperature = st.sidebar.slider(
		"Temperature (T)", min_value=0.1, max_value=3.0, value=1.0, step=0.1,
		help=(
			"Controls randomness/creativity. Low T (0.1-0.8) for conservative melodies. "
			"High T (1.5-3.0) for experimental, novel melodies."
		),
	)
	length = st.sidebar.number_input(
		"Number of notes to generate", min_value=50, max_value=1500, value=200, step=10
	)
	instrument_name = st.sidebar.selectbox("Instrument", INSTRUMENT_OPTIONS, index=0)
	program = instrument_name_to_program(instrument_name)

	st.sidebar.markdown("<div class='block-title'>Seed Control</div>", unsafe_allow_html=True)
	seed_mode = st.sidebar.radio("Initial sequence", ["Random Seed", "Select from Dataset Track"], index=0)
	seed_choice: Optional[str] = None
	if seed_mode == "Select from Dataset Track":
		options = list_top_midi_filenames(base_path, top_k=5)
		seed_choice = st.sidebar.selectbox("Choose MIDI seed", options) if options else None

	return {
		"model_file": model_file,
		"sf2_file": sf2_file,
		"temperature": float(temperature),
		"length": int(length),
		"program": int(program),
		"instrument_name": instrument_name,
		"seed_mode": seed_mode,
		"seed_choice": seed_choice,
	}


def _load_seed(base_path: Path, seed_mode: str, seed_choice: Optional[str]) -> List[int]:
	if seed_mode == "Select from Dataset Track" and seed_choice:
		for midi_path in find_dataset_midis(base_path):
			if midi_path.name == seed_choice:
				return extract_seed_from_midi(midi_path)
	# Random seed fallback
	return []


def _pm_to_midi_bytes(pm: pretty_midi.PrettyMIDI) -> bytes:
	buf = io.BytesIO()
	pm.write(buf)
	return buf.getvalue()


def render_compose() -> None:
	base_path = Path.cwd()
	controls = _sidebar_controls(base_path)

	# Status area
	st.markdown("### Generation Status & Action")
	# Check for model availability
	model_available = False
	model_source = ""
	
	if controls["model_file"] is not None:
		model_available = True
		model_source = "uploaded model"
	elif "last_trained_model_path" in st.session_state:
		model_path = Path(st.session_state["last_trained_model_path"])
		if model_path.exists():
			model_available = True
			model_source = f"recently trained model ({model_path.name})"
	else:
		# Check for existing model files
		model_files = sorted(base_path.glob("*.h5")) + sorted(base_path.glob("*.keras"))
		if model_files:
			model_available = True
			model_source = f"found model file ({model_files[0].name})"
	
	if model_available:
		st.success(f"✅ Model available: {model_source}")
	else:
		st.warning("⚠️ No model loaded. Using built-in fallback generator for demo. Train or upload a model for better results.")

	col_a, col_b = st.columns([1, 3])
	with col_a:
		compose_clicked = st.button("✨ Compose New Melody", use_container_width=True)
	with col_b:
		st.caption("The AI will compose based on your sidebar settings.")

	if compose_clicked:
		with st.spinner("The AI is composing... please wait."):
			model = None
			
			# Load model if provided
			if controls["model_file"] is not None:
				try:
					# Save uploaded model to temp file
					with tempfile.NamedTemporaryFile(delete=False, suffix=".h5") as tmp_file:
						tmp_file.write(controls["model_file"].getbuffer())
						tmp_path = Path(tmp_file.name)
					
					model = load_model(tmp_path)
					# Clean up temp file
					tmp_path.unlink()
				except Exception as e:
					st.error(f"Failed to load model: {e}")
					model = None
			
			# Also check for recently trained model in session state
			if model is None and "last_trained_model_path" in st.session_state:
				try:
					model_path = Path(st.session_state["last_trained_model_path"])
					if model_path.exists():
						model = load_model(model_path)
				except Exception:
					pass
			
			# Check for model files in current directory
			if model is None:
				model_files = sorted(base_path.glob("*.h5")) + sorted(base_path.glob("*.keras"))
				if model_files:
					try:
						model = load_model(model_files[0])
					except Exception:
						pass
			
			# Generate music
			if model is not None:
				# Use actual model
				seed_notes = None
				
				# Get seed notes in model format
				if controls["seed_mode"] == "Select from Dataset Track" and controls["seed_choice"]:
					for midi_path in find_dataset_midis(base_path):
						if midi_path.name == controls["seed_choice"]:
							seed_notes = extract_seed_notes_for_model(midi_path, seq_length=SEQ_LENGTH)
							break
				
				# If no seed from file, use default seed
				if seed_notes is None or len(seed_notes) < SEQ_LENGTH:
					# Create default seed: middle C scale
					default_pitches = [60, 62, 64, 65, 67, 69, 71, 72]
					default_steps = [0.25] * len(default_pitches)
					default_durations = [0.25] * len(default_pitches)
					# Pad to SEQ_LENGTH
					while len(default_pitches) < SEQ_LENGTH:
						default_pitches.extend([72, 71, 69, 67, 65, 64, 62, 60])
						default_steps.extend([0.25] * 8)
						default_durations.extend([0.25] * 8)
					seed_notes = np.stack([
						np.array(default_pitches[:SEQ_LENGTH]),
						np.array(default_steps[:SEQ_LENGTH]),
						np.array(default_durations[:SEQ_LENGTH])
					], axis=1)
				
				# Generate using model
				generated_df = generate_music(
					model=model,
					seed_notes=seed_notes,
					num_predictions=controls["length"],
					temperature=controls["temperature"],
					vocab_size=VOCAB_SIZE,
					seq_length=SEQ_LENGTH,
				)
				
				# Convert to MIDI
				temp_midi = base_path / "_temp_generated.mid"
				pm = notes_to_midi(
					generated_df,
					out_file=temp_midi,
					instrument_name=controls["instrument_name"],
				)
				midi_bytes = _pm_to_midi_bytes(pm)
				temp_midi.unlink()  # Clean up
				
				# Extract pitches for visualization
				sequence = generated_df["pitch"].tolist()
				
			else:
				# Fallback generator
				seed_pitches = _load_seed(base_path, controls["seed_mode"], controls["seed_choice"]) 
				sequence = generate_sequence_fallback(
					seed_pitches=seed_pitches,
					length=controls["length"],
					temperature=controls["temperature"],
				)
				pm = build_pretty_midi_from_pitches(sequence, program=controls["program"]) 
				midi_bytes = _pm_to_midi_bytes(pm)
			
			# Audio synthesis (always generate, with or without SoundFont)
			wav_bytes: Optional[bytes] = None
			soundfont_path: Optional[Path] = None
			
			if controls["sf2_file"] is not None:
				sf2_tmp = base_path / "_temp_soundfont.sf2"
				with open(sf2_tmp, "wb") as f:
					f.write(controls["sf2_file"].getbuffer())
				soundfont_path = sf2_tmp
			
			# Synthesize audio (will use SoundFont if available, otherwise simple synthesis)
			try:
				# Debug: Check note pitches
				all_pitches = []
				for inst in pm.instruments:
					for note in inst.notes:
						all_pitches.append(note.pitch)
				
				if all_pitches:
					min_pitch = min(all_pitches)
					max_pitch = max(all_pitches)
					avg_pitch = sum(all_pitches) / len(all_pitches)
					
					# Warn if pitches are too low
					if min_pitch < 21:
						st.warning(f"⚠️ Low pitches detected (min: {min_pitch}). Transposing to audible range.")
				
				wav_bytes = synthesize_pretty_midi_to_wav_bytes(pm, soundfont_path)
				if wav_bytes is None:
					st.warning("⚠️ Audio synthesis failed. This may be due to all pitches being too low (pitch 0) or silent notes. Check console for errors.")
				else:
					# Verify WAV bytes are valid
					if len(wav_bytes) < 1000:  # WAV header alone is ~44 bytes, but very short files might be invalid
						st.warning(f"⚠️ Generated audio file is very small ({len(wav_bytes)} bytes). This may indicate an issue.")
			except Exception as e:
				st.error(f"Audio synthesis error: {e}")
				import traceback
				st.code(traceback.format_exc())
				wav_bytes = None
			
			# Clean up temp SoundFont file
			if soundfont_path is not None and soundfont_path.exists():
				soundfont_path.unlink()

			st.session_state["last_sequence"] = sequence
			st.session_state["last_midi_bytes"] = midi_bytes
			st.session_state["last_wav_bytes"] = wav_bytes
			st.session_state["last_metrics"] = {
				"total_notes": len(sequence),
				"est_duration": estimate_duration_seconds(len(sequence)),
				"instrument": controls["instrument_name"],
				"temperature": controls["temperature"],
			}

	# Output section
	st.markdown("### Output")
	if "last_midi_bytes" in st.session_state:
		midi_bytes = st.session_state["last_midi_bytes"]
		wav_bytes = st.session_state.get("last_wav_bytes")
		metrics = st.session_state.get("last_metrics", {})

		with st.container():
			c1, c2 = st.columns(2)
			c1.metric("Total Notes", f"{metrics.get('total_notes', 0)}")
			c2.metric("Estimated Duration", f"{metrics.get('est_duration', 0)} seconds")

			st.markdown("#### 🎵 Listen to the AI's Composition")
			
			# Audio preview
			if wav_bytes is not None:
				st.audio(wav_bytes, format="audio/wav")
				if controls.get("sf2_file") is None:
					st.caption("💡 Using simple sine wave synthesis. Upload a SoundFont (.sf2) in the sidebar for better quality instrument sounds.")
			else:
				st.warning("⚠️ Audio synthesis failed. You can still download and play the MIDI file.")

			# MIDI download and playback instructions
			col1, col2 = st.columns([2, 1])
			with col1:
				st.download_button(
					label="📥 Download MIDI File",
					data=midi_bytes,
					file_name="gfgmusicgenerate.mid",
					mime="audio/midi",
					use_container_width=True,
				)
			with col2:
				with st.expander("🎹 How to Play MIDI"):
					st.markdown("""
					**Online Players:**
					- [Online Sequencer](https://onlinesequencer.net)
					- [MIDI Player](https://midiplayer.com)
					
					**Desktop Software:**
					- Windows: Windows Media Player, VLC
					- macOS: QuickTime, GarageBand
					- Linux: VLC, Audacious
					
					**Or use:** Any MIDI-compatible music software
					""")

		# Visualization
		st.markdown("#### Visualizing the Generated Note Sequence")
		sequence = st.session_state.get("last_sequence", [])
		if sequence:
			idx = list(range(len(sequence)))
			fig = px.scatter(x=idx, y=sequence, labels={"x": "Note Index", "y": "Pitch (MIDI)"})
			fig.update_layout(template="plotly_dark", height=360, margin=dict(l=10, r=10, t=10, b=10))
			st.plotly_chart(fig, use_container_width=True)
	else:
		st.info("Click '✨ Compose New Melody' to generate and view results.")


