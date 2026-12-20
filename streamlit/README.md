# Orbital Decay Telemetry Dashboard (Streamlit)

Presentation-ready Streamlit dashboard for the Champion Variant D Satellite Orbital Decay model. All inference executes remotely against the deployed Hugging Face Space ([`adityamoolya/orbital-decay-prediction`](https://huggingface.co/spaces/adityamoolya/orbital-decay-prediction)) via `gradio_client` — no local `joblib` model files are loaded.

## Dashboard Modes

1. **Paste Space-Track JSON / TLE / CelesTrak GP History:**
   - Accepts **Space-Track OMM JSON** (arrays `[{...}, {...}]` or pasted comma-separated objects `{...}, {...},`), standard **2-line / 3-line NORAD TLEs**, or **CelesTrak GP CSV** rows (`gp.php?CATNR=...&FORMAT=csv`).
   - Supports pasting epochs **one after another** (via the Append control) or in bulk, and includes an expandable **How Space-Track JSON Should Look** schema example.
   - Pre-loaded with a real held-out test satellite default (**NORAD 45062 / STARLINK-1171**, 20 chronological Space-Track JSON epochs).
   - **Epoch Requirements:** **2+ epochs minimum** (to compute decay rates `Δ/Δt`), **20+ epochs recommended** (to fill the 3/5/10/20 rolling orbital windows and `BSTAR` volatility). `LAUNCH_DATE` is not required; `SEMIMAJOR_AXIS`, `PERIOD`, `APOAPSIS`, and `PERIAPSIS` are automatically derived using WGS72 constants when absent.
2. **Satellite Decay Replay (Test Set):**
   - Scrub epoch-by-epoch through 5 held-out test satellites (`SWIFT`, `STARLINK-1171`, `STARLINK-1357`, `CZ-6A DEB`, `STARLINK-36255`).

## Run Locally

Using the `streamlit/` virtual environment:

```bash
streamlit/.venv/bin/streamlit run streamlit/app.py
```

Or with `uv`:

```bash
uv run --with-requirements streamlit/requirements.txt streamlit run streamlit/app.py
```

Optional environment variables:

```bash
export HF_SPACE_ID="adityamoolya/orbital-decay-prediction"
export HF_TOKEN="hf_..."   # Optional: avoids anonymous ZeroGPU quota limits
```
