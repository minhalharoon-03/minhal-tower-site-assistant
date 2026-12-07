# Tower Site Support Assistant

Minhal Haroon Qazi · JazzWorld AI Associate Programme · Module 8

This demo uses fictional workshop manuals, site and incident data, and panel images. It runs in local mode by default. Optional Groq and OpenAI integrations select evidence types. The workshop data remains the source of the answer.

## Deploy on Streamlit Community Cloud

1. Create a GitHub repository such as `minhal-tower-site-assistant` and initialize it with a README so the upload menu is available. Choose repository visibility appropriate for your course material.
2. Extract this ZIP. In GitHub choose **Add file → Upload files**. Drag the extracted files and folders into the upload area, including the entire `workshop` folder. Keep `app.py`, `assistant.py`, `requirements.txt`, and `packages.txt` at the repository root. The README inside this ZIP is optional if you initialized the repository with one. Commit the upload.
3. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) and connect your GitHub account. Choose **Create app** and the GitHub deployment option. Select your repository, branch `main`, and main file path `app.py`. Choose an available subdomain such as `minhal-tower-site-assistant`.
4. Leave **Advanced settings → Secrets** empty to deploy in key-free local mode, or use one of the configurations below. Choose **Deploy**. Confirm the page loads and copy the actual `streamlit.app` URL for submission. Ensure your graders can open it using the app's sharing settings.

## Optional API configuration

The reference project uses **Groq**, whose API keys are at [GroqCloud API Keys](https://console.groq.com/keys). In Streamlit's **Advanced settings → Secrets**, add:

```toml
TOWER_PROVIDER = "groq"
GROQ_API_KEY = "paste_your_groq_key_here"
```

For OpenAI, create a key at [OpenAI API Keys](https://platform.openai.com/api-keys) and use this configuration instead. OpenAI API billing is separate from ChatGPT billing.

```toml
TOWER_PROVIDER = "openai"
OPENAI_API_KEY = "paste_your_openai_key_here"
```

The Groq default is `llama-3.3-70b-versatile`. The OpenAI default is `gpt-4.1-mini`. Set `TOWER_MODEL` to a compatible model ID to override the default. `TOWER_PROVIDER = "local"` disables both API integrations. Keep actual keys in Streamlit Secrets. You can update them after deployment in **Settings → Secrets**. Never include a key in GitHub, the ZIP, a screenshot, or chat.

The app only contacts an API after a form submission that reaches the optional planner. The planner sends the typed question and selects evidence. Local text retrieval and Tesseract OCR process the bundled fixtures. Public use can consume quota if you configure a provider, so use local mode if you want the demo to use zero API credits.

## Run locally

Use Python 3.11 or 3.12 and install Tesseract on your PATH. Run `python -m pip install -r requirements.txt` and `python -m streamlit run app.py` from this folder. To reproduce the saved workshop evaluation locally, use `TOWER_PROVIDER=local` in your environment and run `python evaluate.py`.
