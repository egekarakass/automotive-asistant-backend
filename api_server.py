import os
import shutil
import threading
import time
from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Depends
from pydantic import BaseModel
import ai_handler
import database
import sqlite3
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
from stt import transcribe_audio
from auth import authenticate, verify_token
from user_auth import register_user, authenticate_user, verify_user_token, verify_user_or_bot
from evaluator import run_evaluation_batch
from dotenv import load_dotenv
import uuid
from fastapi.responses import FileResponse

IMAGE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "downloads")
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
AUDIO_EXTS = {".webm", ".ogg", ".oga", ".m4a", ".mp4", ".mp3", ".wav"}
MEDIA_TYPES = {
    ".webm": "audio/webm", ".ogg": "audio/ogg", ".oga": "audio/ogg",
    ".m4a": "audio/mp4", ".mp4": "audio/mp4", ".mp3": "audio/mpeg", ".wav": "audio/wav",
}
load_dotenv()

app = FastAPI(
    title="Automotive Assistant API",
    description="Otomotiv ve Taşıma Sistemleri Test Arayüzü",
    version="1.0.0"
)

ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "").split(",")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

EVAL_INTERVAL_SECONDS = 900  # 15 dakikada bir
EVAL_BATCH_SIZE = 5  # her turda en fazla 5 mesaj


def _evaluation_loop():
    time.sleep(120)  # açılışta whisper yüklenirken bekle
    while True:
        try:
            run_evaluation_batch(limit=EVAL_BATCH_SIZE)
        except Exception as e:
            print(f"[EVAL LOOP] error: {e}")
        time.sleep(EVAL_INTERVAL_SECONDS)


@app.on_event("startup")
def preload_models():
    database.initialize_database()
    from stt import _get_whisper_model
    print("Ses tanıma modeli yükleniyor (ilk kurulumda internetten indirilebilir, biraz sürebilir)...")
    _get_whisper_model()
    print("Ses tanıma modeli hazır.")

    # Arka plan değerlendirme döngüsünü başlat
    threading.Thread(target=_evaluation_loop, daemon=True).start()


# Metin istekleri için JSON şeması
class TextRequest(BaseModel):
    message: str
    session_id: str | None = None


@app.post("/ask")
def ask(request: TextRequest, current_user: dict = Depends(verify_user_or_bot)):
    session_id = request.session_id or "http_api_unknown"
    owner_id = database.claim_session(session_id, current_user["user_id"], title=request.message[:50])
    if owner_id != current_user["user_id"]:
        raise HTTPException(status_code=403, detail="Bu sohbet başka bir kullanıcıya ait")

    result = ai_handler.get_ai_response(request.message, session_id=session_id)
    database.log_message(
        session_id=session_id,
        user_id=current_user["user_id"],
        username=current_user["username"],
        language=ai_handler.detect_language_for_logging(request.message),
        has_image=False,
        file_path="",
        question=request.message,
        answer=result["response"],
        tool_used=result.get("tool_used", "None"),
        model_used=result.get("model_used", "None"),
        token_usage=result.get("token_usage", 0)
    )
    return ai_handler.sanitize_for_external_response(result)


@app.post("/ask_vision")
def ask_vision(
        image: UploadFile = File(...),
        caption: str = Form(""),
        session_id: str = Form(None),
        current_user: dict = Depends(verify_user_or_bot)
):
    session_id = session_id or "http_api_unknown"
    owner_id = database.claim_session(session_id, current_user["user_id"], title=caption[:50] or "Görsel sohbet")
    if owner_id != current_user["user_id"]:
        raise HTTPException(status_code=403, detail="Bu sohbet başka bir kullanıcıya ait")

    os.makedirs(IMAGE_DIR, exist_ok=True)
    ext = os.path.splitext(image.filename or "")[1].lower()
    if ext not in ALLOWED_IMAGE_EXTS:
        ext = ".jpg"
    stored_name = f"{uuid.uuid4().hex}{ext}"
    stored_path = os.path.join(IMAGE_DIR, stored_name)
    with open(stored_path, "wb") as buffer:
        shutil.copyfileobj(image.file, buffer)

    try:
        result = ai_handler.get_vision_response(stored_path, caption, session_id)

        database.log_message(
            session_id=session_id,
            user_id=current_user["user_id"],
            username=current_user["username"],
            language=ai_handler.detect_language_for_logging(caption),
            has_image=True,
            file_path=stored_name,
            question=caption,
            answer=result["response"],
            tool_used=result.get("tool_used", "None"),
            model_used=result.get("model_used", "None"),
            token_usage=result.get("token_usage", 0)
        )

        return ai_handler.sanitize_for_external_response(result)
    except Exception:
        if os.path.exists(stored_path):
            os.remove(stored_path)
        raise


@app.post("/ask_voice")
def ask_voice(
        audio: UploadFile = File(...),
        session_id: str = Form(None),
        current_user: dict = Depends(verify_user_or_bot)
):
    session_id = session_id or "http_api_unknown"
    owner_id = database.claim_session(session_id, current_user["user_id"], title="Sesli sohbet")
    if owner_id != current_user["user_id"]:
        raise HTTPException(status_code=403, detail="Bu sohbet başka bir kullanıcıya ait")

    os.makedirs(IMAGE_DIR, exist_ok=True)
    ext = os.path.splitext(audio.filename or "")[1].lower()
    if ext not in AUDIO_EXTS:
        ext = ".webm"
    stored_name = f"{uuid.uuid4().hex}{ext}"
    stored_path = os.path.join(IMAGE_DIR, stored_name)
    with open(stored_path, "wb") as buffer:
        shutil.copyfileobj(audio.file, buffer)

    keep_file = False
    try:
        transcribed_text, _ = transcribe_audio(stored_path)
        print(f"[VOICE DEBUG] Transcribed: {transcribed_text!r}")
        if not transcribed_text:
            return {
                "response": "Üzgünüm, ses kaydını anlayamadım. Lütfen tekrar deneyin.",
                "transcribed_text": ""
            }

        result = ai_handler.get_ai_response(transcribed_text, session_id=session_id)

        database.log_message(
            session_id=session_id,
            user_id=current_user["user_id"],
            username=current_user["username"],
            language=ai_handler.detect_language_for_logging(transcribed_text),
            has_image=False,
            file_path=stored_name,
            question=f"[voice] {transcribed_text}",
            answer=result["response"],
            tool_used=result.get("tool_used", "None"),
            model_used=result.get("model_used", "None"),
            token_usage=result.get("token_usage", 0)
        )
        keep_file = True

        sanitized = ai_handler.sanitize_for_external_response(result)
        sanitized["transcribed_text"] = transcribed_text
        return sanitized
    finally:
        if not keep_file and os.path.exists(stored_path):
            os.remove(stored_path)


class LoginRequest(BaseModel):
    username: str
    password: str


@app.get("/my_sessions")
def my_sessions(current_user: dict = Depends(verify_user_token)):
    return database.get_user_sessions(current_user["user_id"])


@app.get("/my_sessions/{session_id}")
def my_session_detail(session_id: str, current_user: dict = Depends(verify_user_token)):
    owner_id = database.get_session_owner(session_id)
    if owner_id != current_user["user_id"]:
        raise HTTPException(status_code=403, detail="Bu sohbete erişim izniniz yok")
    history = database.get_messages_since(session_id, offset=0)
    return {"session_id": session_id, "messages": history}



@app.get("/my_images/{session_id}/{file_name}")
def my_image(session_id: str, file_name: str, current_user: dict = Depends(verify_user_token)):
    owner_id = database.get_session_owner(session_id)
    if owner_id != current_user["user_id"]:
        raise HTTPException(status_code=403, detail="Bu sohbete erişim izniniz yok")
    safe_name = os.path.basename(file_name)
    path = os.path.join(IMAGE_DIR, safe_name)
    if not database.session_has_file(session_id, safe_name) or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Görsel bulunamadı")
    return FileResponse(path, media_type=MEDIA_TYPES.get(os.path.splitext(safe_name)[1].lower()))
@app.post("/admin/login")
def login(request: LoginRequest):
    token = authenticate(request.username, request.password)
    return {"access_token": token, "token_type": "bearer"}


class ManualEvaluation(BaseModel):
    message_id: int
    correct_tool_called: bool
    answer_correct: bool
    notes: str | None = None


@app.post("/admin/evaluations/override")
def override_evaluation(body: ManualEvaluation, admin_user: str = Depends(verify_token)):
    ok = database.log_manual_evaluation(
        body.message_id, body.correct_tool_called, body.answer_correct,
        body.notes, f"manual:{admin_user}"
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Mesaj bulunamadı")
    return {"status": "saved"}


@app.post("/admin/run_evaluation")
async def trigger_evaluation(limit: int = 50, admin_user: str = Depends(verify_token)):
    success_count, total = run_evaluation_batch(limit=limit)
    return {
        "status": "completed",
        "evaluated": success_count,
        "total_attempted": total
    }

@app.get("/admin/images/{session_id}/{file_name}")
def admin_image(session_id: str, file_name: str, admin_user: str = Depends(verify_token)):
    safe_name = os.path.basename(file_name)
    path = os.path.join(IMAGE_DIR, safe_name)
    if not database.session_has_file(session_id, safe_name) or not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Görsel bulunamadı")
    return FileResponse(path, media_type=MEDIA_TYPES.get(os.path.splitext(safe_name)[1].lower()))

@app.get("/admin/sessions")
def list_sessions(limit: int = 50, admin_user: str = Depends(verify_token)):
    conn = sqlite3.connect(database.DB_NAME)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()
    cursor.execute("""
                   SELECT session_id,
                          COUNT(*)       as message_count,
                          MAX(timestamp) as last_activity,
                          MIN(timestamp) as started_at,
                          MAX(username)  as username,
                          MAX(language) as language
                   FROM messages
                   GROUP BY session_id
                   ORDER BY last_activity DESC
                       LIMIT ?
                   """, (limit,))
    rows = [dict(r) for r in cursor.fetchall()]
    conn.close()
    return rows


@app.get("/admin/sessions/{session_id}")
def get_session_detail(session_id: str, admin_user: str = Depends(verify_token)):
    conn = sqlite3.connect(database.DB_NAME)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("""
                   SELECT id, question, answer, tool_used, model_used, has_image, file_path, timestamp
                   FROM messages
                   WHERE session_id = ?
                   ORDER BY timestamp ASC
                   """, (session_id,))
    messages = [dict(r) for r in cursor.fetchall()]
    for m in messages:
        m["file_path"] = os.path.basename(m["file_path"]) if m.get("file_path") else None

    cursor.execute("""
                   SELECT api_name, request_endpoint, response_data, timestamp
                   FROM api_logs
                   WHERE session_id = ?
                   ORDER BY timestamp ASC
                   """, (session_id,))
    tool_calls = [dict(r) for r in cursor.fetchall()]

    cursor.execute("""
                   SELECT *
                   FROM evaluations
                   WHERE session_id = ?
                   ORDER BY timestamp ASC
                   """, (session_id,))
    evaluations = [dict(r) for r in cursor.fetchall()]

    cursor.execute("SELECT summary FROM session_summaries WHERE session_id = ?", (session_id,))
    summary_row = cursor.fetchone()
    summary = summary_row["summary"] if summary_row else None

    conn.close()
    return {
        "session_id": session_id,
        "summary": summary,
        "messages": messages,
        "tool_calls": tool_calls,
        "evaluations": evaluations
    }


@app.get("/admin/stats")
def get_stats(admin_user: str = Depends(verify_token)):
    conn = sqlite3.connect(database.DB_NAME)
    conn.row_factory = sqlite3.Row
    cursor = conn.cursor()

    cursor.execute("SELECT model_used, COUNT(*) as c FROM messages GROUP BY model_used")
    model_usage = [dict(r) for r in cursor.fetchall()]

    cursor.execute("SELECT language, COUNT(*) as c FROM messages GROUP BY language")
    language_dist = [dict(r) for r in cursor.fetchall()]

    cursor.execute("SELECT has_image, COUNT(*) as c FROM messages GROUP BY has_image")
    image_ratio = [dict(r) for r in cursor.fetchall()]

    cursor.execute("""
                   SELECT SUM(CASE WHEN tool_rel = 1 AND correct_tool_called = 1 THEN 1 ELSE 0 END) as correct_tool,
                          SUM(CASE WHEN tool_rel = 1 THEN 1 ELSE 0 END)                             as tool_total,
                          SUM(CASE WHEN answer_correct = 1 THEN 1 ELSE 0 END)                       as correct_answer,
                          COUNT(*)                                                                  as total
                   FROM (SELECT *,
                                (COALESCE(actual_tool, 'None') NOT IN ('None', 'none', '')
                                    OR COALESCE(expected_tool, 'none') NOT IN ('none', 'None', '')) AS tool_rel
                         FROM evaluations
                         WHERE id IN (SELECT MAX(id) FROM evaluations GROUP BY message_id))
                   """)
    eval_summary = dict(cursor.fetchone())

    conn.close()
    return {
        "model_usage": model_usage,
        "language_distribution": language_dist,
        "image_ratio": image_ratio,
        "evaluation_summary": eval_summary
    }


class AuthRequest(BaseModel):
    username: str
    password: str


@app.post("/register")
def register(request: AuthRequest):
    token = register_user(request.username, request.password)
    return {"access_token": token, "token_type": "bearer"}


@app.post("/login")
def user_login(request: AuthRequest):
    token = authenticate_user(request.username, request.password)
    return {"access_token": token, "token_type": "bearer"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)