import os
import io
from pathlib import Path

import streamlit as st


APP_TITLE = "Interactive RNN Music Generator 🎶"


def setup_page() -> None:
	st.set_page_config(
		page_title=APP_TITLE,
		page_icon="🎶",
		layout="wide",
		initial_sidebar_state="expanded",
	)
	# Minimal dark styling accents (Streamlit already supports dark theme from settings)
	st.markdown(
		"""
		<style>
		:root {
			--accent: #00e5ff; /* electric cyan */
		}
		/* Accent buttons */
		div.stButton > button:first-child {
			background: linear-gradient(90deg, var(--accent), #00bcd4);
			color: #000;
			border: 0;
			box-shadow: 0 0 12px rgba(0, 229, 255, 0.4);
		}
		/* Section titles */
		.block-title {
			font-weight: 700;
			font-size: 1.1rem;
			letter-spacing: .02em;
			color: var(--accent);
			margin-bottom: .25rem;
		}
		/* Cards */
		.card {
			padding: 1rem;
			border-radius: 12px;
			background: rgba(255,255,255,0.04);
			border: 1px solid rgba(255,255,255,0.06);
		}
		</style>
		""",
		unsafe_allow_html=True,
	)


def page_home() -> None:
	st.markdown(f"## {APP_TITLE}")
	st.caption("Dark DAW-inspired interface. Tune creativity and instantly listen to results.")

	st.info(
		"Use the sidebar to upload a model, pick temperature, length, instrument, and seed. Then click `✨ Compose New Melody`."
	)

	with st.expander("What can I control?", expanded=False):
		st.markdown(
			"- Temperature T controls randomness.\n"
			"- Song length controls number of notes.\n"
			"- Instrument changes playback program.\n"
			"- Seed can be random or chosen from dataset."
		)


def page_compose() -> None:
	from ui_app.pages.compose import render_compose
	render_compose()


def page_train() -> None:
	from ui_app.pages.train import render_train
	render_train()


def main() -> None:
	setup_page()

	st.sidebar.title("Controls")
	page = st.sidebar.radio(
		"Navigate",
		("Home", "Train", "Compose"),
		index=1,
		help="Switch between pages: Train a model or Compose music.",
	)

	if page == "Home":
		page_home()
	elif page == "Train":
		page_train()
	else:
		page_compose()


if __name__ == "__main__":
	main()


