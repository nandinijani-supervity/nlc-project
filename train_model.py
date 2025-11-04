#!/usr/bin/env python3
"""Standalone script to train the RNN music generation model."""

import sys
from pathlib import Path

try:
	import tensorflow as tf
except ImportError:
	print("ERROR: TensorFlow is not installed.")
	print("Please install it with: pip install tensorflow")
	sys.exit(1)

from ui_app.model_training import (
	SEQ_LENGTH,
	VOCAB_SIZE,
	train_model,
)
from ui_app.utils import DEFAULT_DATASET_DIR_NAMES, find_dataset_midis


def main():
	"""Train the model."""
	base_path = Path.cwd()
	
	# Find MIDI files
	print("🔍 Searching for MIDI files...")
	midi_files = []
	
	for dirname in DEFAULT_DATASET_DIR_NAMES:
		dir_path = base_path / dirname
		if dir_path.exists() and dir_path.is_dir():
			mids = sorted(dir_path.glob("**/*.mid"))
			# Filter out __MACOSX files
			mids = [m for m in mids if "__MACOSX" not in str(m)]
			if mids:
				midi_files.extend(mids)
				break
	
	if not midi_files:
		# Fallback: search current directory
		midi_files = sorted([m for m in base_path.glob("*.mid") if "__MACOSX" not in str(m)])
	
	if not midi_files:
		print("❌ ERROR: No MIDI files found!")
		print(f"   Searched in: {DEFAULT_DATASET_DIR_NAMES}")
		print(f"   Also searched: {base_path}")
		sys.exit(1)
	
	print(f"✅ Found {len(midi_files)} MIDI file(s):")
	for i, mf in enumerate(midi_files[:10], 1):
		print(f"   {i}. {mf.name}")
	if len(midi_files) > 10:
		print(f"   ... and {len(midi_files) - 10} more")
	
	# Training parameters
	output_model = base_path / "music_rnn_model.h5"
	epochs = 10
	batch_size = 64
	max_files = None  # Use all files
	
	print(f"\n📋 Training Configuration:")
	print(f"   Model output: {output_model}")
	print(f"   Epochs: {epochs}")
	print(f"   Batch size: {batch_size}")
	print(f"   Sequence length: {SEQ_LENGTH}")
	print(f"   Max files: {len(midi_files)} (all)")
	
	# Confirm
	response = input("\n🚀 Start training? (y/n): ").strip().lower()
	if response != 'y':
		print("Training cancelled.")
		return
	
	print("\n🎵 Starting training...")
	print("   This may take a few minutes...\n")
	
	try:
		def progress(msg):
			print(f"   {msg}")
		
		model, history = train_model(
			midi_files=midi_files,
			output_path=output_model,
			epochs=epochs,
			batch_size=batch_size,
			max_files=max_files,
			progress_callback=progress,
		)
		
		print(f"\n✅ Training complete!")
		print(f"   Model saved to: {output_model}")
		
		if history and "loss" in history:
			final_loss = history["loss"][-1] if history["loss"] else "N/A"
			print(f"   Final loss: {final_loss:.6f}")
		
		# Calculate model size
		model_size_mb = output_model.stat().st_size / (1024 * 1024)
		print(f"   Model size: {model_size_mb:.2f} MB")
		
		print("\n🎉 You can now use this model in the Streamlit app!")
		
	except KeyboardInterrupt:
		print("\n\n⚠️  Training interrupted by user.")
		sys.exit(1)
	except Exception as e:
		print(f"\n❌ ERROR during training: {e}")
		import traceback
		traceback.print_exc()
		sys.exit(1)


if __name__ == "__main__":
	main()

