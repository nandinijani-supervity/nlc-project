"""Training page for the Streamlit app."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional

import pandas as pd
import streamlit as st

from ui_app.model_training import (
	SEQ_LENGTH,
	VOCAB_SIZE,
	build_model,
	load_training_data,
	train_model,
)
from ui_app.utils import find_dataset_midis


def render_train() -> None:
	"""Render the training page."""
	st.markdown("## Train Model")

	st.info(
		"Load your MIDI dataset, configure training parameters, and train a new RNN model. "
		"The trained model will be saved and can be used in the Compose page."
	)

	base_path = Path.cwd()

	# Dataset selection
	st.markdown("### Dataset Selection")
	dataset_dir_options = ["Dataset-Music-Generation-Using-RNN", "data", "dataset", "Custom Path"]
	dataset_choice = st.selectbox(
		"Dataset Location",
		dataset_dir_options,
		index=0,
		help="Select where your MIDI dataset is located",
	)

	midi_files: List[Path] = []
	if dataset_choice == "Custom Path":
		custom_path = st.text_input("Enter custom path", value=".")
		if custom_path:
			try:
				midi_files = sorted(Path(custom_path).glob("**/*.mid"))
			except Exception:
				st.error("Invalid path")
				midi_files = []
	else:
		midi_files = find_dataset_midis(base_path / dataset_choice if dataset_choice != "Custom Path" else base_path)

	if midi_files:
		st.success(f"Found {len(midi_files)} MIDI files")
		with st.expander("View MIDI files"):
			for i, f in enumerate(midi_files[:20], 1):  # Show first 20
				st.text(f"{i}. {f.name}")
			if len(midi_files) > 20:
				st.text(f"... and {len(midi_files) - 20} more")
	else:
		st.warning("No MIDI files found. Please check your dataset location.")

	# Training parameters
	st.markdown("### Training Parameters")

	col1, col2 = st.columns(2)
	with col1:
		max_files = st.number_input(
			"Max files to use",
			min_value=1,
			max_value=min(len(midi_files), 100) if midi_files else 10,
			value=min(5, len(midi_files)) if midi_files else 5,
			help="Limit the number of MIDI files to process",
		)
		epochs = st.number_input("Epochs", min_value=1, max_value=100, value=10)
		batch_size = st.number_input("Batch size", min_value=8, max_value=256, value=64, step=8)

	with col2:
		buffer_size = st.number_input(
			"Buffer size", min_value=100, max_value=10000, value=5000, step=100
		)
		seq_length = st.number_input("Sequence length", min_value=10, max_value=50, value=SEQ_LENGTH)
		vocab_size = st.number_input("Vocabulary size", min_value=64, max_value=256, value=VOCAB_SIZE)

	# Model save location
	st.markdown("### Model Save Location")
	model_name = st.text_input(
		"Model filename",
		value="music_rnn_model.h5",
		help="The trained model will be saved as this filename",
	)
	model_path = base_path / model_name

	# Training button
	st.markdown("### Start Training")

	ready_to_train = bool(midi_files) and len(midi_files) > 0 and model_name.strip()

	if ready_to_train:
		train_button = st.button("🚀 Start Training", type="primary", use_container_width=True)

		if train_button:
			try:
				# Progress tracking
				progress_placeholder = st.empty()
				status_placeholder = st.empty()
				chart_placeholder = st.empty()
				
				# Store losses for live chart
				losses_data = {"epoch": [], "loss": []}

				def progress_callback(message: str):
					status_placeholder.info(f"📊 {message}")

				# Load and validate data first
				with status_placeholder.container():
					st.info("📂 Loading MIDI data...")
				
				try:
					all_notes = load_training_data(midi_files[:max_files], max_files=None)
					if all_notes.empty:
						st.error("No valid notes found in MIDI files")
						return
					
					with status_placeholder.container():
						st.success(f"✅ Loaded {len(all_notes)} notes from {min(max_files, len(midi_files))} file(s)")
					
				except Exception as e:
					st.error(f"Error loading data: {e}")
					import traceback
					with st.expander("Error details"):
						st.code(traceback.format_exc(), language="python")
					return

				# Show model architecture
				with st.expander("📐 Model Architecture", expanded=False):
					st.code(f"""
Input Shape: ({seq_length}, 3)
LSTM Units: 128
Outputs:
  - Pitch: Dense(64) - categorical
  - Step: Dense(1) - regression
  - Duration: Dense(1) - regression
					""".strip())

				# Train model with live updates
				progress_bar = progress_placeholder.progress(0, text="Starting training...")
				
				# Custom callback to update Streamlit
				import tensorflow as tf
				class LiveProgressCallback(tf.keras.callbacks.Callback):
					def __init__(self, total_epochs):
						self.total_epochs = total_epochs
						self.epoch_losses = []
					
					def on_epoch_end(self, epoch, logs=None):
						logs = logs or {}
						current_loss = logs.get('loss', 0)
						self.epoch_losses.append(current_loss)
						
						# Update progress bar
						progress = (epoch + 1) / self.total_epochs
						progress_bar.progress(
							progress,
							text=f"Epoch {epoch + 1}/{self.total_epochs} - Loss: {current_loss:.6f}"
						)
						
						# Update status
						with status_placeholder.container():
							st.info(f"📊 Epoch {epoch + 1}/{self.total_epochs} - Loss: {current_loss:.6f}")
						
						# Update chart data
						losses_data["epoch"].append(epoch + 1)
						losses_data["loss"].append(current_loss)
						
						# Update live chart
						if len(losses_data["epoch"]) > 1:
							chart_df = pd.DataFrame(losses_data)
							chart_placeholder.line_chart(
								chart_df.set_index("epoch")["loss"],
								use_container_width=True
							)

				# Train model directly with live updates
				import numpy as np
				import tensorflow as tf
				from ui_app.model_training import create_sequences, KEY_ORDER
				
				# Prepare data
				all_notes = load_training_data(midi_files[:max_files], max_files=None)
				train_notes = np.stack([all_notes[key] for key in KEY_ORDER], axis=1)
				seq_ds = create_sequences(train_notes, seq_length=seq_length + 1, vocab_size=vocab_size)
				train_ds = seq_ds.shuffle(buffer_size).batch(batch_size)
				
				# Build and train model
				model = build_model(seq_length=seq_length, vocab_size=vocab_size)
				progress_bar.progress(0, text="Training model...")
				live_callback = LiveProgressCallback(epochs)
				history = model.fit(train_ds, epochs=epochs, verbose=0, callbacks=[live_callback])
				
				# Save model
				model_path.parent.mkdir(parents=True, exist_ok=True)
				model.save(str(model_path))

				# Final progress
				progress_bar.progress(1.0, text="Training complete!")
				
				# Display results
				st.success(f"✅ Training complete! Model saved to: `{model_path}`")

				# Show final training history
				if history and history.history:
					st.markdown("#### 📈 Final Training History")
					final_chart_df = pd.DataFrame({
						"epoch": list(range(1, epochs + 1)),
						"loss": history.history.get("loss", [])
					})
					st.line_chart(final_chart_df.set_index("epoch")["loss"], use_container_width=True)
					
					# Show metrics
					col1, col2, col3 = st.columns(3)
					if "loss" in history.history:
						col1.metric("Final Loss", f"{history.history['loss'][-1]:.6f}")
					if "pitch_loss" in history.history:
						col2.metric("Pitch Loss", f"{history.history['pitch_loss'][-1]:.6f}")
					if "step_loss" in history.history and "duration_loss" in history.history:
						col3.metric("Step/Dur Loss", f"{history.history['step_loss'][-1]:.4f}/{history.history['duration_loss'][-1]:.4f}")

				# Save to session state for easy access
				st.session_state["last_trained_model_path"] = str(model_path)
				st.session_state["trained_model_available"] = True

				st.balloons()

			except Exception as e:
				st.error(f"Training failed: {e}")
				import traceback
				st.code(traceback.format_exc(), language="python")

	else:
		st.info("Configure dataset and parameters above, then click 'Start Training'")

	# Show existing models
	st.markdown("---")
	st.markdown("### Existing Models")
	model_files = sorted(base_path.glob("*.h5")) + sorted(base_path.glob("*.keras"))
	if model_files:
		st.info(f"Found {len(model_files)} model file(s):")
		for mf in model_files:
			size_mb = mf.stat().st_size / (1024 * 1024)
			st.text(f"📁 {mf.name} ({size_mb:.2f} MB)")
	else:
		st.info("No trained models found. Train a model above to create one.")

