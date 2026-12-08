# StudyLens AI — NotebookLM-style PDF learning app

A Streamlit application built with Python and the Gemini API. It supports six workflows:

1. PDF explanations with page-aware source references
2. Exam-oriented study guides
3. MCQ quizzes with automatic scoring and explanations
4. Narrated MP4 video overviews with scene cards and subtitles
5. PDF question answering using retrieval-augmented generation (RAG)
6. PowerPoint slide generation with speaker notes

## Project files

- `app.py` — complete Streamlit application
- `requirements.txt` — Python dependencies
- `README.md` — setup and usage guide

## Important notes

- The application currently uses Gemini Flash (`gemini-2.0-flash`) for text generation and `gemini-embedding-001` for embeddings. If Google changes model availability for your API project, update `MODEL` or `EMBED_MODEL` near the top of `app.py` to a model enabled in your Google AI Studio project.
- PDF extraction uses PyMuPDF. It extracts selectable text. Scanned/image-only PDFs require OCR before upload.
- RAG uses Gemini embeddings and in-memory cosine-similarity vector search. Uploaded content and vectors are held in the current Streamlit session; they are not a permanent database.
- Video output is a real MP4: generated scene cards, narration from gTTS, and subtitle text are combined using FFmpeg. It is not a static image with audio, but the visuals are template-based rather than bespoke AI-generated animations. gTTS needs an internet connection and has limited language/voice controls. Urdu voice availability may vary.
- PowerPoint notes are included where supported by the installed `python-pptx` version.
- Large PDFs may incur Gemini API costs and take time to embed. Process smaller batches if needed.
- Never commit API keys or uploaded private PDFs to a public GitHub repository.

## 1. Get a Gemini API key

1. Open [Google AI Studio](https://aistudio.google.com/app/apikey).
2. Create an API key.
3. Keep it private.

## 2. Run locally

Use Python 3.10 or newer.

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

Set the key as an environment variable:

```bash
# Windows PowerShell
$env:GEMINI_API_KEY="YOUR_API_KEY"

# macOS/Linux
export GEMINI_API_KEY="YOUR_API_KEY"
```

Start the app:

```bash
streamlit run app.py
```

You can also paste the key into the password field in the app sidebar. That key remains in the active Streamlit session.

## 3. Run in Google Colab

Upload `app.py` and `requirements.txt` to the Colab session, then run:

```python
!pip -q install -r requirements.txt
```

Set the key without writing it into the notebook:

```python
import os, getpass
os.environ["GEMINI_API_KEY"] = getpass.getpass("Gemini API key: ")
```

Install and start a Streamlit tunnel:

```python
!npm -q install -g localtunnel
!streamlit run app.py --server.port 8501 --server.address 0.0.0.0 > streamlit.log 2>&1 &
!lt --port 8501
```

Open the HTTPS URL printed by LocalTunnel. Colab sessions are temporary; files and processes disappear when the runtime stops. Do not use a public tunnel for confidential PDFs.

## 4. Use the app

1. Add your Gemini API key in the sidebar or environment.
2. Upload one or more text-based PDF files.
3. Click **Process PDFs** and wait for extraction and embedding.
4. Choose one of the six feature tabs.
5. Download generated text, MP4, or PPTX outputs using the download buttons.

## 5. RAG workflow

The app:
1. Extracts text page-by-page and stores the PDF filename and page number.
2. Splits text into overlapping chunks.
3. Generates Gemini document embeddings.
4. Embeds each question as a retrieval query.
5. Finds the most similar chunks using cosine similarity.
6. Sends only the retrieved excerpts to Gemini and asks it to cite filename and page.

The app uses in-memory vectors rather than FAISS or a hosted vector database to keep the Colab setup simple. For a larger production application, use a persistent vector database, authentication, file-size limits, background jobs, and per-user data isolation.

## 6. Troubleshooting

- **API key error:** confirm the key is valid and that the Gemini models are enabled for your project.
- **Model not found:** change `MODEL` and/or `EMBED_MODEL` in `app.py` to currently available model IDs.
- **No PDF text:** the file may be scanned. OCR it first, then upload the searchable PDF.
- **Embedding errors or quota limits:** reduce the number/size of PDFs and try again later.
- **Video rendering fails:** make sure FFmpeg is available, gTTS has internet access, and the chosen narration language is supported.
- **Urdu narration:** the text output can be Urdu, but gTTS voice availability and quality may vary. Review the generated audio before using it.
- **PowerPoint notes:** if speaker notes are absent, upgrade `python-pptx`.

## Security and limitations

This is a functional learning-project starter, not a production SaaS deployment. Do not upload confidential or regulated documents unless you have reviewed Google's API data handling terms and your own deployment security. Add authentication, upload limits, rate limiting, persistent storage controls, logging safeguards, and explicit deletion controls before public deployment.
