"""Model training and loading utilities for RNN Music Generation."""

import collections
import io
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd
import pretty_midi
import tensorflow as tf

# Model hyperparameters
SEQ_LENGTH = 20
VOCAB_SIZE = 128
KEY_ORDER = ["pitch", "step", "duration"]


def midi_to_notes(midi_file: Path) -> pd.DataFrame:
	"""Convert a MIDI file to a DataFrame of notes."""
	try:
		pm = pretty_midi.PrettyMIDI(str(midi_file))
		instrument = pm.instruments[0] if pm.instruments else None
		if instrument is None:
			# Return empty DataFrame with correct columns
			return pd.DataFrame(columns=["pitch", "start", "end", "step", "duration"])

		notes = collections.defaultdict(list)
		sorted_notes = sorted(instrument.notes, key=lambda note: note.start)
		if not sorted_notes:
			return pd.DataFrame(columns=["pitch", "start", "end", "step", "duration"])

		prev_start = sorted_notes[0].start
		for note in sorted_notes:
			start = note.start
			end = note.end
			notes["pitch"].append(note.pitch)
			notes["start"].append(start)
			notes["end"].append(end)
			notes["step"].append(start - prev_start)
			notes["duration"].append(end - start)
			prev_start = start

		return pd.DataFrame({name: np.array(value) for name, value in notes.items()})
	except Exception as e:
		print(f"Error processing {midi_file}: {e}")
		return pd.DataFrame(columns=["pitch", "start", "end", "step", "duration"])


def create_sequences(
	train_notes: np.ndarray,
	seq_length: int = SEQ_LENGTH,
	vocab_size: int = VOCAB_SIZE,
) -> tf.data.Dataset:
	"""Create sequences from training notes."""
	sequences = []
	targets = []
	num_seq = train_notes.shape[0] - seq_length
	if num_seq <= 0:
		# Need at least seq_length + 1 notes
		raise ValueError(f"Need at least {seq_length + 1} notes, got {train_notes.shape[0]}")

	for i in range(num_seq):
		# Sequence: normalize pitch by vocab_size, keep step and duration as-is
		sequence = train_notes[i : i + seq_length - 1, :] / np.array([vocab_size, 1, 1])
		# Target: keep pitch as integer (for SparseCategoricalCrossentropy), 
		# step and duration in original scale (for MSE)
		target = train_notes[i + seq_length].copy()
		# Ensure pitch is an integer (0-127) for SparseCategoricalCrossentropy
		target[0] = int(target[0])
		# Step and duration remain as floats in original scale
		sequences.append(sequence)
		targets.append(target)

	sequences = np.array(sequences)
	targets = np.array(targets)

	dataset = tf.data.Dataset.from_tensor_slices(
		(
			sequences,
			{"pitch": targets[:, 0], "step": targets[:, 1], "duration": targets[:, 2]},
		)
	)
	return dataset


def build_model(seq_length: int = SEQ_LENGTH, vocab_size: int = VOCAB_SIZE) -> tf.keras.Model:
	"""Build the RNN model architecture."""
	layer = tf.keras.layers
	learning_rate = 0.005

	input_data = tf.keras.Input(shape=(seq_length, 3))
	x = layer.LSTM(128)(input_data)
	outputs = {
		"pitch": tf.keras.layers.Dense(vocab_size, name="pitch")(x),  # Changed from 64 to vocab_size (128) to match full pitch range
		"step": tf.keras.layers.Dense(1, name="step")(x),
		"duration": tf.keras.layers.Dense(1, name="duration")(x),
	}

	model = tf.keras.Model(input_data, outputs)

	loss = {
		"pitch": tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
		"step": tf.keras.losses.MeanSquaredError(),
		"duration": tf.keras.losses.MeanSquaredError(),
	}

	optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
	model.compile(
		loss=loss,
		loss_weights={"pitch": 0.05, "step": 1.0, "duration": 1.0},
		optimizer=optimizer,
	)

	return model


def load_training_data(midi_files: List[Path], max_files: Optional[int] = None) -> pd.DataFrame:
	"""Load and concatenate notes from multiple MIDI files."""
	all_notes = []
	files_to_process = midi_files[:max_files] if max_files else midi_files

	for f in files_to_process:
		notes = midi_to_notes(f)
		if not notes.empty:
			all_notes.append(notes)

	if not all_notes:
		raise ValueError("No valid notes found in MIDI files")

	return pd.concat(all_notes, ignore_index=True)


def train_model(
	midi_files: List[Path],
	output_path: Path,
	epochs: int = 10,
	batch_size: int = 64,
	buffer_size: int = 5000,
	max_files: Optional[int] = None,
	seq_length: int = SEQ_LENGTH,
	vocab_size: int = VOCAB_SIZE,
	progress_callback: Optional[callable] = None,
) -> Tuple[tf.keras.Model, dict]:
	"""
	Train the model on MIDI files.

	Returns:
		(model, training_history)
	"""
	# Load data
	all_notes = load_training_data(midi_files, max_files=max_files)
	train_notes = np.stack([all_notes[key] for key in KEY_ORDER], axis=1)

	# Create sequences
	seq_ds = create_sequences(train_notes, seq_length=seq_length + 1, vocab_size=vocab_size)
	train_ds = seq_ds.shuffle(buffer_size).batch(batch_size)

	# Build model
	model = build_model(seq_length=seq_length, vocab_size=vocab_size)

	# Train with progress callback
	if progress_callback:
		progress_callback(f"Starting training with {len(all_notes)} notes, {epochs} epochs...")

	# Custom callback for Streamlit progress
	class StreamlitProgressCallback(tf.keras.callbacks.Callback):
		def __init__(self, progress_callback, total_epochs):
			self.progress_callback = progress_callback
			self.total_epochs = total_epochs
			self.epoch_losses = []

		def on_epoch_end(self, epoch, logs=None):
			logs = logs or {}
			current_loss = logs.get('loss', 0)
			self.epoch_losses.append(current_loss)
			
			losses_str = ', '.join([f"{l:.4f}" for l in self.epoch_losses[-5:]])  # Last 5 losses
			self.progress_callback(
				f"Epoch {epoch + 1}/{self.total_epochs} - Loss: {current_loss:.6f} | Recent: [{losses_str}]"
			)

	callbacks = []
	if progress_callback:
		callbacks.append(StreamlitProgressCallback(progress_callback, epochs))

	history = model.fit(train_ds, epochs=epochs, verbose=0, callbacks=callbacks)

	# Save model
	output_path.parent.mkdir(parents=True, exist_ok=True)
	model.save(str(output_path))

	return model, history.history


def load_model(model_path: Path) -> tf.keras.Model:
	"""Load a saved Keras model."""
	try:
		return tf.keras.models.load_model(str(model_path), compile=True)
	except Exception as e:
		raise ValueError(f"Failed to load model from {model_path}: {e}")


def predict_next_note(
	notes: np.ndarray, model: tf.keras.Model, temperature: float
) -> Tuple[int, float, float]:
	"""
	Predict the next note given a sequence of notes.

	Returns:
		(pitch, step, duration)
	"""
	assert temperature > 0, "Temperature must be positive"
	inputs = np.expand_dims(notes, 0)
	predictions = model.predict(inputs, verbose=0)

	pitch_logits = predictions["pitch"]
	step = predictions["step"]
	duration = predictions["duration"]

	# Apply temperature
	pitch_logits /= temperature

	# Sample pitch
	pitch = tf.random.categorical(pitch_logits, num_samples=1)
	pitch = tf.squeeze(pitch, axis=-1)

	# Extract step and duration
	duration = tf.squeeze(duration, axis=-1)
	step = tf.squeeze(step, axis=-1)

	# Ensure non-negative
	step = tf.maximum(0, step)
	duration = tf.maximum(0, duration)

	return int(pitch), float(step), float(duration)


def generate_music(
	model: tf.keras.Model,
	seed_notes: np.ndarray,
	num_predictions: int,
	temperature: float = 1.0,
	vocab_size: int = VOCAB_SIZE,
	seq_length: int = SEQ_LENGTH,
) -> pd.DataFrame:
	"""
	Generate music using the model.

	Args:
		model: The trained model
		seed_notes: Initial sequence of notes (shape: (seq_length, 3))
		num_predictions: Number of notes to generate
		temperature: Temperature for sampling
		vocab_size: Vocabulary size for normalization
		seq_length: Sequence length

	Returns:
		DataFrame with columns: pitch, step, duration, start, end
	"""
	# Normalize seed notes
	input_notes = seed_notes[:seq_length] / np.array([vocab_size, 1, 1])

	generated_notes = []
	prev_start = 0.0

	for _ in range(num_predictions):
		pitch, step, duration = predict_next_note(input_notes, model, temperature)
		start = prev_start + step
		end = start + duration

		input_note = (pitch, step, duration)
		generated_notes.append((*input_note, start, end))

		# Update input sequence (sliding window)
		input_notes = np.delete(input_notes, 0, axis=0)
		input_notes = np.append(input_notes, np.expand_dims(input_note, 0), axis=0)
		prev_start = start

	return pd.DataFrame(generated_notes, columns=(*KEY_ORDER, "start", "end"))


def extract_seed_notes_for_model(midi_path: Path, seq_length: int = SEQ_LENGTH) -> Optional[np.ndarray]:
	"""Extract seed notes from MIDI file in the format needed for model input."""
	try:
		notes_df = midi_to_notes(midi_path)
		if notes_df.empty or len(notes_df) < seq_length:
			return None
		# Convert to numpy array with pitch, step, duration
		seed_array = np.stack([notes_df[key] for key in KEY_ORDER], axis=1)
		return seed_array[:seq_length]
	except Exception:
		return None


def notes_to_midi(
	notes: pd.DataFrame,
	out_file: Path,
	instrument_name: str = "Acoustic Grand Piano",
	velocity: int = 100,
) -> pretty_midi.PrettyMIDI:
	"""Convert notes DataFrame to MIDI file."""
	pm = pretty_midi.PrettyMIDI()
	instrument = pretty_midi.Instrument(
		program=pretty_midi.instrument_name_to_program(instrument_name)
	)

	prev_start = 0.0
	for _, row in notes.iterrows():
		start = float(prev_start + row["step"])
		end = float(start + row["duration"])
		note = pretty_midi.Note(
			velocity=velocity,
			pitch=int(row["pitch"]),
			start=start,
			end=end,
		)
		instrument.notes.append(note)
		prev_start = start

	pm.instruments.append(instrument)
	pm.write(str(out_file))
	return pm

