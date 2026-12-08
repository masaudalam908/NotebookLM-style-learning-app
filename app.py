import os
import re
import io
import json
import math
import tempfile
import textwrap
from pathlib import Path

import streamlit as st
import fitz
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from google import genai
from google.genai import types
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

# ---------------------------- Configuration ----------------------------
st.set_page_config(page_title="StudyLens AI", page_icon="📚", layout="wide")
MODEL = "gemini-3.8-flash"
EMBED_MODEL = "gemini-embedding-001"
MAX_CHUNK_CHARS = 1800
CHUNK_OVERLAP = 250

st.markdown("""
<style>
.main {background:#f7f9fc}
.block-container {padding-top:1.4rem; max-width:1250px}
.hero {padding:1.35rem 1.6rem;border-radius:18px;background:linear-gradient(120deg,#152b55,#3568a8);color:white;margin-bottom:1rem}
.hero h1 {margin:0;color:white;font-size:2rem}
.hero p {margin:.35rem 0 0;color:#e5efff}
div[data-testid="stMetric"] {background:white;padding:12px;border-radius:12px;border:1px solid #e8edf5}
</style>
""", unsafe_allow_html=True)

st.markdown('<div class="hero"><h1>📚 StudyLens AI</h1><p>Your PDFs, explained. Learn, practise, ask questions, create videos and slides.</p></div>', unsafe_allow_html=True)

# ---------------------------- Helpers ----------------------------
def get_client():
    key = st.session_state.get("api_key") or os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    return genai.Client(api_key=key)

def generate_text(client, prompt, temperature=0.3):
    """Call Gemini and show a useful, non-secret error instead of a raw traceback."""
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=temperature)
        )
        text = (response.text or "").strip()
        if not text:
            st.error("Gemini returned an empty response. Please try again or shorten the request.")
            st.stop()
        return text
    except Exception as exc:
        # The Google Gen AI SDK already retries transient 5xx errors automatically.
        status = getattr(exc, "code", None)
        api_message = getattr(exc, "message", None)
        if status == 400:
            message = "Gemini rejected this request. Try selecting fewer PDF pages or using a shorter prompt."
        elif status in (401, 403):
            message = "Authentication or permission failed. Check the GEMINI_API_KEY secret and confirm that the Gemini API is enabled for that key's project."
        elif status == 404:
            message = f"The model '{MODEL}' is unavailable to this API key. Verify the model ID and API access."
        elif status == 429:
            message = "Gemini rate limit or quota reached. Wait before trying again and review your API usage limits."
        elif isinstance(status, int) and status >= 500:
            message = "Gemini's servers returned a temporary error after automatic retries. Wait 1–2 minutes and try again. If it continues, check the Google AI status and try a shorter request."
        else:
            message = "Gemini request failed. Check the API key, model access, quota, and Streamlit Cloud logs."
        detail = f"HTTP {status}" if status is not None else type(exc).__name__
        if api_message:
            # Keep a short diagnostic detail; never print the API key or request contents.
            detail += f" — {str(api_message)[:240]}"
        st.error(message)
        st.caption(f"Diagnostic: {detail}")
        st.stop()

def extract_pdf(uploaded_file):
    doc = fitz.open(stream=uploaded_file.getvalue(), filetype="pdf")
    pages = []
    for page_no, page in enumerate(doc, start=1):
        txt = page.get_text("text").strip()
        if txt:
            pages.append({"source": uploaded_file.name, "page": page_no, "text": txt})
    return pages

def split_text(text, size=MAX_CHUNK_CHARS, overlap=CHUNK_OVERLAP):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(". ", start + size // 2, end)
            if boundary > start:
                end = boundary + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks

def build_chunks(pages):
    chunks = []
    for p in pages:
        for part in split_text(p["text"]):
            chunks.append({**p, "text": part})
    return chunks

def embed_texts(client, texts):
    vectors = []
    # Small batches keep requests manageable.
    for i in range(0, len(texts), 64):
        batch = texts[i:i+64]
        result = client.models.embed_content(
            model=EMBED_MODEL,
            contents=batch,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_DOCUMENT")
        )
        vectors.extend([np.asarray(e.values, dtype=np.float32) for e in result.embeddings])
    arr = np.vstack(vectors)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    return arr / np.maximum(norms, 1e-12)

def retrieve(client, question, k=6):
    chunks = st.session_state.get("chunks", [])
    vectors = st.session_state.get("vectors")
    if not chunks or vectors is None:
        return []
    q_result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=question,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
    )
    q = np.asarray(q_result.embeddings[0].values, dtype=np.float32)
    q = q / max(np.linalg.norm(q), 1e-12)
    scores = vectors @ q
    indices = np.argsort(scores)[::-1][:k]
    return [{**chunks[int(i)], "score": float(scores[int(i)])} for i in indices]

def source_label(item):
    return f'{item["source"]}, page {item["page"]}'

def make_context(items):
    return "\n\n".join(
        f'[Source: {source_label(x)}]\n{x["text"]}' for x in items
    )

def answer_from_docs(client, question, language="English", k=6):
    hits = retrieve(client, question, k)
    if not hits:
        return "Please upload and index at least one text-based PDF first.", []
    prompt = f"""You are a careful study assistant. Answer in {language}.
Use only the supplied PDF excerpts. If the excerpts do not contain the answer, say so clearly.
Do not invent facts or page numbers. Explain simply and cite claims using [filename, page N].
Question: {question}

PDF EXCERPTS:
{make_context(hits)}

Write a clear, useful answer with inline source citations."""
    return generate_text(client, prompt), hits

def export_text_file(content, filename="study_notes.txt"):
    return content.encode("utf-8")

def clean_json(text):
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    return json.loads(text)

def load_font(size):
    for candidate in ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                      "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf"]:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size)
    return ImageFont.load_default()

def render_video(script, language, title):
    """Render narrated scene cards into an MP4. Requires ffmpeg and gTTS network access."""
    try:
        from gtts import gTTS
        import imageio.v2 as imageio
        import imageio_ffmpeg
    except Exception as exc:
        raise RuntimeError("Install gTTS, imageio and imageio-ffmpeg to render videos.") from exc

    scenes = script.get("scenes", [])
    if not scenes:
        raise ValueError("The generated video script contains no scenes.")
    work = Path(tempfile.mkdtemp(prefix="studylens_video_"))
    frames = []
    audio_paths = []
    font_title, font_body, font_small = load_font(48), load_font(31), load_font(22)
    for idx, scene in enumerate(scenes):
        img = Image.new("RGB", (1280, 720), (245, 248, 253))
        draw = ImageDraw.Draw(img)
        # Decorative header and scene progress indicator
        draw.rounded_rectangle((48, 42, 1232, 678), radius=28, fill=(255,255,255), outline=(218,228,242), width=3)
        draw.rounded_rectangle((48, 42, 1232, 155), radius=26, fill=(24,48,88))
        draw.text((86, 75), title[:48], font=font_title, fill="white")
        heading = str(scene.get("heading", f"Scene {idx+1}"))
        draw.text((90, 205), heading[:58], font=font_title, fill=(28,55,95))
        bullets = scene.get("visual_points", []) or [scene.get("narration", "")]
        y = 300
        for point in bullets[:4]:
            wrapped = textwrap.wrap(str(point), width=62)
            for line in wrapped[:2]:
                draw.ellipse((98, y+10, 112, y+24), fill=(44,116,190))
                draw.text((132, y), line, font=font_body, fill=(45,58,76))
                y += 48
            y += 12
        # Simple visual diagram / concept motif
        draw.rounded_rectangle((900, 310, 1150, 530), radius=20, fill=(232,241,252), outline=(125,165,210), width=3)
        draw.text((940, 355), f"{idx+1:02d}", font=load_font(88), fill=(40,94,155))
        draw.text((930, 465), "KEY IDEA", font=font_small, fill=(55,78,105))
        subtitle = str(scene.get("subtitle", heading))
        draw.rectangle((48, 600, 1232, 678), fill=(20,35,59))
        draw.text((78, 623), subtitle[:100], font=font_small, fill="white")
        frame_path = work / f"frame_{idx:03d}.png"
        img.save(frame_path)
        frames.append(str(frame_path))
        speech = str(scene.get("narration", heading))
        lang_code = "ur" if language.lower().startswith("urdu") else "en"
        audio_path = work / f"audio_{idx:03d}.mp3"
        gTTS(text=speech, lang=lang_code).save(str(audio_path))
        audio_paths.append(str(audio_path))

    # Combine scene images and speech using ffmpeg. Each scene is held for audio duration.
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    concat_file = work / "concat.txt"
    durations = []
    import subprocess
    for ap in audio_paths:
        probe = subprocess.run([ffmpeg, "-i", ap], capture_output=True, text=True)
        match = re.search(r"Duration: (\d+):(\d+):(\d+\.\d+)", probe.stderr)
        duration = int(match.group(1))*3600 + int(match.group(2))*60 + float(match.group(3)) if match else 8.0
        durations.append(max(duration, 2.0))
    with open(concat_file, "w", encoding="utf-8") as f:
        for frame, duration in zip(frames, durations):
            f.write(f"file '{frame}'\nduration {duration:.3f}\n")
        f.write(f"file '{frames[-1]}'\n")
    silent = work / "silent.mp4"
    subprocess.run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(concat_file),
                    "-vf", "format=yuv420p", "-r", "24", str(silent)],
                   check=True, capture_output=True)
    audio_list = work / "audio_list.txt"
    with open(audio_list, "w", encoding="utf-8") as f:
        for ap in audio_paths:
            f.write(f"file '{ap}'\n")
    combined_audio = work / "voice.mp3"
    subprocess.run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(audio_list),
                    "-c", "copy", str(combined_audio)], check=True, capture_output=True)
    output = work / "study_overview.mp4"
    subprocess.run([ffmpeg, "-y", "-i", str(silent), "-i", str(combined_audio),
                    "-shortest", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k", str(output)],
                   check=True, capture_output=True)
    return output.read_bytes()

def create_presentation(client, title, content, language):
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    prompt = f"""Create a PowerPoint outline from this PDF content in {language}.
Return ONLY valid JSON: {{"slides":[{{"title":"...","bullets":["..."],"speaker_notes":"..."}}]}}
Make 7 to 10 slides, concise and accurate. Include an introduction, core concepts, examples and conclusion.
CONTENT:
{content[:24000]}"""
    data = clean_json(generate_text(client, prompt))
    for i, item in enumerate(data.get("slides", [])[:12]):
        layout = prs.slide_layouts[6]
        slide = prs.slides.add_slide(layout)
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = RGBColor(246, 249, 253)
        band = slide.shapes.add_shape(1, 0, 0, prs.slide_width, Inches(1.35))
        band.fill.solid()
        band.fill.fore_color.rgb = RGBColor(22, 48, 88)
        band.line.fill.background()
        title_box = slide.shapes.add_textbox(Inches(.65), Inches(.28), Inches(12), Inches(.8))
        tf = title_box.text_frame
        tf.text = str(item.get("title", f"Slide {i+1}"))
        tf.paragraphs[0].font.size = Pt(30)
        tf.paragraphs[0].font.bold = True
        tf.paragraphs[0].font.color.rgb = RGBColor(255,255,255)
        body = slide.shapes.add_textbox(Inches(.9), Inches(1.8), Inches(11.6), Inches(4.9))
        tf = body.text_frame
        tf.word_wrap = True
        for j, bullet in enumerate(item.get("bullets", [])[:7]):
            p = tf.paragraphs[0] if j == 0 else tf.add_paragraph()
            p.text = str(bullet)
            p.level = 0
            p.font.size = Pt(23)
            p.font.color.rgb = RGBColor(42,57,78)
            p.space_after = Pt(16)
        # python-pptx supports speaker notes in current versions.
        notes = str(item.get("speaker_notes", ""))
        try:
            slide.notes_slide.notes_text_frame.text = notes
        except Exception:
            pass
    out = io.BytesIO()
    prs.save(out)
    return out.getvalue()

# ---------------------------- Sidebar ----------------------------
with st.sidebar:
    st.header("⚙️ Settings")
    api_key_input = st.text_input("Gemini API key", type="password",
                                  help="Stored only in this active Streamlit session.")
    if api_key_input:
        st.session_state["api_key"] = api_key_input
    language = st.selectbox("Output language", ["English", "Urdu"])
    st.caption("Get a Gemini API key from Google AI Studio. Never publish your key in GitHub.")
    st.divider()
    st.caption("StudyLens AI • PDF-grounded learning workspace")

client = get_client()
if not client:
    st.info("Add your Gemini API key in the sidebar or set GEMINI_API_KEY in your environment to begin.")
    st.stop()

# ---------------------------- Upload and indexing ----------------------------
st.subheader("1. Add your study material")
uploads = st.file_uploader("Upload one or more text-based PDF files", type=["pdf"],
                           accept_multiple_files=True)
col_a, col_b = st.columns([1, 3])
with col_a:
    index_button = st.button("📥 Process PDFs", type="primary", use_container_width=True)
with col_b:
    st.caption("PDFs are processed in memory for this session. Scanned/image-only PDFs need OCR before their text can be searched.")

if index_button:
    if not uploads:
        st.warning("Please upload at least one PDF.")
    else:
        with st.spinner("Extracting PDF text and creating Gemini embeddings..."):
            all_pages = []
            for uploaded in uploads:
                all_pages.extend(extract_pdf(uploaded))
            chunks = build_chunks(all_pages)
            if not chunks:
                st.error("No selectable text was found. This may be a scanned PDF; run OCR first.")
            else:
                vectors = embed_texts(client, [x["text"] for x in chunks])
                st.session_state["pages"] = all_pages
                st.session_state["chunks"] = chunks
                st.session_state["vectors"] = vectors
                st.session_state["pdf_names"] = [u.name for u in uploads]
                st.success(f"Indexed {len(uploads)} PDF(s), {len(all_pages)} pages and {len(chunks)} text chunks.")

chunks = st.session_state.get("chunks", [])
if chunks:
    st.caption("Loaded: " + ", ".join(st.session_state.get("pdf_names", [])))
    st.caption(f'{len(chunks)} searchable text chunks ready')

tabs = st.tabs(["📖 PDF Explanation", "📝 Study Guides", "🧠 MCQs & Quizzes",
                "🎬 Video Overviews", "💬 Ask your PDFs", "📊 PowerPoint Slides"])

# ---------------------------- Tab 1: Explanation ----------------------------
with tabs[0]:
    st.subheader("Chapter-wise and topic-wise PDF explanation")
    exp_scope = st.radio("Explain", ["Whole selected PDF collection", "A specific topic"], horizontal=True)
    topic = st.text_input("Topic or chapter name", placeholder="e.g. Database normalization") if exp_scope == "A specific topic" else "the uploaded PDF collection"
    if st.button("Generate explanation", key="explain", disabled=not chunks):
        with st.spinner("Preparing a structured explanation..."):
            hits = retrieve(client, topic if exp_scope == "A specific topic" else "Give an overview of all chapters and topics", 12)
            prompt = f"""Explain {topic} in {language} using ONLY these PDF extracts.
Organize the response by chapter and topic where possible. Include:
1. simple introduction and definitions, 2. detailed explanation in beginner-friendly language,
3. examples, 4. important points, 5. short summary.
Mention the source PDF and page number for each section. Do not invent chapter titles.
EXTRACTS:
{make_context(hits)}"""
            result = generate_text(client, prompt)
        st.markdown(result)
        st.download_button("Download explanation (.txt)", export_text_file(result),
                           "pdf_explanation.txt", "text/plain")

# ---------------------------- Tab 2: Study guides ----------------------------
with tabs[1]:
    st.subheader("Generate exam-ready study guides")
    guide_type = st.selectbox("Study guide format", ["Complete study notes", "Quick revision sheet", "Exam preparation pack"])
    guide_topic = st.text_input("Optional topic focus", key="guide_topic", placeholder="Leave blank for all uploaded material")
    if st.button("Create study guide", key="guide", disabled=not chunks):
        query = guide_topic or "main concepts, definitions, and important topics"
        hits = retrieve(client, query, 12)
        prompt = f"""Create {guide_type} in {language} based only on these PDF excerpts.
Include clear headings, detailed but understandable notes, important definitions, key points,
examples, likely short questions with answers, long questions with structured answers,
and a final revision checklist. Cite source PDF/page references. Avoid unsupported facts.
EXTRACTS:
{make_context(hits)}"""
        with st.spinner("Generating your study guide..."):
            result = generate_text(client, prompt)
        st.markdown(result)
        st.download_button("Download study guide (.txt)", result.encode("utf-8"),
                           "study_guide.txt", "text/plain")

# ---------------------------- Tab 3: Quizzes ----------------------------
with tabs[2]:
    st.subheader("Build a quiz from your PDFs")
    quiz_topic = st.text_input("Quiz topic", placeholder="e.g. Relational algebra")
    quiz_count = st.slider("Number of MCQs", 5, 20, 10)
    quiz_level = st.selectbox("Difficulty", ["Mixed", "Easy", "Medium", "Hard"])
    quiz_format = st.selectbox("Question format", ["MCQs", "True / False", "Short answer", "Mixed"])
    if st.button("Generate quiz", key="quiz_generate", disabled=not chunks):
        hits = retrieve(client, quiz_topic or "important concepts", 12)
        prompt = f"""Generate {quiz_count} {quiz_level} quiz questions in {language} using ONLY the extracts.
Question format: {quiz_format}. For MCQs, use four options and answer as A/B/C/D.
For True/False, use options ["True","False"] and answer exactly "True" or "False".
For short answer, use an empty options array and provide a concise model answer in "answer".
For Mixed, include a balanced mixture of all three types.
Return ONLY JSON: {{"questions":[{{"type":"mcq|true_false|short_answer","question":"...","options":["A. ...","B. ...","C. ...","D. ..."],"answer":"A","explanation":"...","source":"filename, page N"}}]}}
Make distractors plausible where applicable. Do not include markdown.
EXTRACTS:
{make_context(hits)}"""
        with st.spinner("Creating quiz..."):
            try:
                quiz = clean_json(generate_text(client, prompt))
                st.session_state["quiz"] = quiz.get("questions", [])
                st.session_state["quiz_submitted"] = False
            except Exception as exc:
                st.error(f"Could not parse quiz output. Please try again. Details: {exc}")

    questions = st.session_state.get("quiz", [])
    if questions:
        with st.form("quiz_form"):
            answers = {}
            for i, q in enumerate(questions):
                qtype = str(q.get("type", "mcq")).lower()
                st.markdown(f"**Q{i+1}. {q.get('question','')}**")
                if qtype == "short_answer":
                    answers[i] = st.text_input("Your answer", key=f"q_{i}")
                else:
                    options = q.get("options", []) or ["True", "False"]
                    answers[i] = st.radio("Choose one", options, key=f"q_{i}", index=None)
                st.caption(q.get("source", "PDF source"))
            submitted = st.form_submit_button("Submit answers")
        if submitted:
            score = 0
            for i, q in enumerate(questions):
                selected = (answers.get(i) or "").strip()
                correct_raw = str(q.get("answer", "")).strip()
                qtype = str(q.get("type", "mcq")).lower()
                if qtype == "short_answer":
                    key_terms = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", correct_raw) if len(w) > 3]
                    is_correct = bool(selected) and (
                        selected.lower() == correct_raw.lower() or
                        (key_terms and sum(term in selected.lower() for term in key_terms) >= max(1, math.ceil(len(key_terms)*0.6)))
                    )
                elif qtype == "true_false":
                    is_correct = selected.lower() == correct_raw.lower()
                else:
                    is_correct = selected[:1].upper() == correct_raw[:1].upper()
                if is_correct:
                    score += 1
            st.session_state["quiz_result"] = {"answers": answers, "score": score}
        if "quiz_result" in st.session_state:
            result = st.session_state["quiz_result"]
            st.metric("Your score", f'{result["score"]} / {len(questions)}',
                      f'{(result["score"]/len(questions))*100:.0f}%')
            for i, q in enumerate(questions):
                correct = str(q.get("answer", "")).strip()
                selected = str(result["answers"].get(i) or "").strip()
                st.markdown(f"**Q{i+1}. {q.get('question','')}**")
                st.write(f"Your answer: {selected or 'Not answered'}")
                st.write(f"Correct answer / model answer: {correct}")
                st.write(q.get("explanation", ""))
                st.caption(q.get("source", ""))
        quiz_text = "\n\n".join(
            f'{i+1}. {q.get("question")}\n' + "\n".join(q.get("options", [])) +
            f'\nAnswer: {q.get("answer")}\nExplanation: {q.get("explanation")}'
            for i, q in enumerate(questions))
        st.download_button("Download quiz with answer explanations (.txt)",
                           quiz_text.encode("utf-8"), "quiz.txt", "text/plain")

# ---------------------------- Tab 4: Video ----------------------------
with tabs[3]:
    st.subheader("Create an educational MP4 overview")
    video_topic = st.text_input("Video topic", placeholder="e.g. Introduction to artificial intelligence")
    scene_count = st.slider("Number of scenes", 3, 8, 5)
    if st.button("Generate MP4 video", key="video", disabled=not chunks):
        hits = retrieve(client, video_topic or "overview of the uploaded material", 12)
        prompt = f"""Create a short educational video storyboard in {language}.
Return ONLY JSON: {{"scenes":[{{"heading":"...","visual_points":["...","..."],"narration":"A natural spoken paragraph, 45-70 words.","subtitle":"Short subtitle"}}]}}
Create exactly {scene_count} scenes with a logical teaching sequence. Keep narration factual and grounded.
Use concise visual points that fit on a slide. Do not use markdown.
PDF EXTRACTS:
{make_context(hits)}"""
        try:
            with st.spinner("Writing storyboard and rendering narrated scenes. This can take several minutes..."):
                storyboard = clean_json(generate_text(client, prompt))
                video_bytes = render_video(storyboard, language, video_topic or "PDF Learning Overview")
            st.video(video_bytes)
            st.download_button("Download MP4 video", video_bytes, "study_overview.mp4", "video/mp4")
            st.caption("Video uses generated scene cards, spoken narration and on-screen subtitles. Scene visuals are illustrative rather than custom-generated textbook diagrams.")
        except Exception as exc:
            st.error(f"Video creation failed: {exc}")
            st.info("Check that ffmpeg is available, gTTS can reach the internet, and your selected language is supported.")

# ---------------------------- Tab 5: Chat ----------------------------
with tabs[4]:
    st.subheader("Ask questions grounded in your PDFs")
    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []
    for entry in st.session_state["chat_history"]:
        with st.chat_message(entry["role"]):
            st.markdown(entry["content"])
    question = st.chat_input("Ask a question about your uploaded PDFs...", disabled=not chunks)
    if question:
        st.session_state["chat_history"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Searching your PDFs..."):
                response, hits = answer_from_docs(client, question, language)
            st.markdown(response)
            if hits:
                with st.expander("Retrieved PDF sources"):
                    for hit in hits:
                        st.write(f'• {source_label(hit)} · relevance {hit["score"]:.3f}')
            st.session_state["chat_history"].append({"role": "assistant", "content": response})
    if st.button("Clear chat"):
        st.session_state["chat_history"] = []
        st.rerun()

# ---------------------------- Tab 6: Slides ----------------------------
with tabs[5]:
    st.subheader("Create a PowerPoint presentation")
    slide_title = st.text_input("Presentation title", value="PDF Study Overview")
    if st.button("Generate PowerPoint", key="slides", disabled=not chunks):
        all_text = "\n\n".join(p["text"] for p in st.session_state.get("pages", []))
        try:
            with st.spinner("Generating slide outline and building .pptx..."):
                pptx_bytes = create_presentation(client, slide_title, all_text, language)
            st.success("PowerPoint created.")
            st.download_button("Download PowerPoint (.pptx)", pptx_bytes,
                               "study_presentation.pptx",
                               "application/vnd.openxmlformats-officedocument.presentationml.presentation")
        except Exception as exc:
            st.error(f"Slide generation failed: {exc}")
            st.info("Try a smaller PDF collection or a shorter presentation title.")

st.divider()
st.caption("StudyLens AI is an educational assistant. Verify important material against your original PDFs. Scanned PDFs require OCR; very large collections may need batching or persistent vector storage.")
