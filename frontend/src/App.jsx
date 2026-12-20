import { useState, useRef, useEffect } from "react";
import AuthScreen from "./components/AuthScreen";
import Sidebar from "./components/Sidebar";
import { t, getLang, setLang } from "./i18n";
import { Capacitor } from "@capacitor/core";
import { TextToSpeech } from "@capacitor-community/text-to-speech";
import "./App.css";

const API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";

export default function App() {
  const [token, setToken] = useState(() => localStorage.getItem("user_token"));
  const [username, setUsername] = useState(() => localStorage.getItem("username"));
  const [lang, setLangState] = useState(getLang());
  const [sessionId, setSessionId] = useState(() => crypto.randomUUID());
  const [sidebarRefresh, setSidebarRefresh] = useState(0);

  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [isRecording, setIsRecording] = useState(false);
  const [pendingImage, setPendingImage] = useState(null);
  const [speakingId, setSpeakingId] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(false);
  const [pending, setPending] = useState(0);

  const mediaRecorderRef = useRef(null);
  const audioChunksRef = useRef([]);
  const messagesEndRef = useRef(null);
  const fileInputRef = useRef(null);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, pending]);

  function toggleLang() {
    const newLang = lang === "tr" ? "en" : "tr";
    setLang(newLang);
    setLangState(newLang);
  }

  const [theme, setTheme] = useState(() => localStorage.getItem("chat_theme") || "light");

useEffect(() => {
  document.documentElement.setAttribute("data-theme", theme);
  localStorage.setItem("chat_theme", theme);
}, [theme]);

function toggleTheme() {
  setTheme((t) => (t === "light" ? "dark" : "light"));
}

  function handleAuthSuccess(newToken, newUsername) {
    setToken(newToken);
    setUsername(newUsername);
  }

  function handleLogout() {
    localStorage.removeItem("user_token");
    localStorage.removeItem("username");
    setToken(null);
    setUsername(null);
  }

  function handleNewChat() {
    setSidebarOpen(false);
    setSessionId(crypto.randomUUID());
    setMessages([]);
  }

  async function handleSelectSession(id) {
    setSidebarOpen(false);
    setSessionId(id);
    try {
      const res = await fetch(`${API_BASE}/my_sessions/${id}`, {
        headers: { Authorization: `Bearer ${token}` },
      });
      if (res.status === 401) return handleLogout();
      if (!res.ok) return;
      const data = await res.json();
      if (!Array.isArray(data.messages)) return;
          const loaded = (
      await Promise.all(
        data.messages.map(async (m) => {
          const items = [];
          const fp = m.file_path;
          const isAudio = !!fp && /\.(webm|ogg|oga|m4a|mp4|mp3|wav)$/i.test(fp);
          if (fp && !fp.startsWith("temp_") && (m.has_image || isAudio)) {
            const url = await fetchImageUrl(id, fp);
            if (url) {
              items.push({ content: url, sender: "user", type: isAudio ? "audio" : "image", id: crypto.randomUUID() });
            }
          }
          const q = (m.question || "").replace(/^\[voice\]\s*/, "");
          if (q) {
            items.push({ content: q, sender: "user", type: "text", id: crypto.randomUUID() });
          }
          items.push({ content: m.answer, sender: "bot", type: "text", id: crypto.randomUUID() });
          return items;
        })
      )
    ).flat();
      setMessages(loaded);
    } catch (err) {
      console.error(err);
    }
  }

    async function speak(text, id) {
    const lang = /[çğıöşüÇĞİÖŞÜ]/.test(text) ? "tr-TR" : "en-US";
    const clean = text.replace(/^\s*[-•]\s+/gm, "");

    if (Capacitor.isNativePlatform()) {
      if (speakingId === id) {
        await TextToSpeech.stop().catch(() => {});
        setSpeakingId(null);
        return;
      }
      try {
        await TextToSpeech.stop().catch(() => {});
        setSpeakingId(id);
        await TextToSpeech.speak({
          text: clean,
          lang,
          rate: 1.0,
          pitch: 1.0,
          volume: 1.0,
          category: "ambient",
        });
      } catch (err) {
        console.error(err);
      } finally {
        setSpeakingId((cur) => (cur === id ? null : cur));
      }
      return;
    }

    if (!("speechSynthesis" in window)) return;
    if (speakingId === id) {
      window.speechSynthesis.cancel();
      setSpeakingId(null);
      return;
    }
    window.speechSynthesis.cancel();
    const utterance = new SpeechSynthesisUtterance(clean);
    utterance.lang = lang;
    utterance.onend = () => setSpeakingId(null);
    window.speechSynthesis.speak(utterance);
    setSpeakingId(id);
  }

  function addMessage(content, sender, type) {
    setMessages((prev) => [...prev, { content, sender, type, id: crypto.randomUUID() }]);
  }

  function authHeader() {
    return { Authorization: `Bearer ${token}` };
  }

  async function sendText(message) {
    addMessage(message, "user", "text");
    setInput("");

    setPending((p) => p + 1);
    try {
      const res = await fetch(`${API_BASE}/ask`, {
        method: "POST",
        headers: { "Content-Type": "application/json", ...authHeader() },
        body: JSON.stringify({ message, session_id: sessionId }),
      });
      if (res.status === 401) return handleLogout();
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      addMessage(data.response, "bot", "text");
      setSidebarRefresh((k) => k + 1);
    } catch (err) {
      addMessage(t("connectionError", lang), "bot", "text");
      console.error(err);
    } finally {
      setPending((p) => p - 1);
    }
  }

  async function sendImage(file, caption) {
    const imageUrl = URL.createObjectURL(file);
    addMessage(imageUrl, "user", "image");
    if (caption) addMessage(caption, "user", "text");

    const formData = new FormData();
    formData.append("image", file);
    formData.append("caption", caption || "");
    formData.append("session_id", sessionId);

    setPending((p) => p + 1);
    try {
      const res = await fetch(`${API_BASE}/ask_vision`, {
        method: "POST",
        headers: authHeader(),
        body: formData,
      });
      if (res.status === 401) return handleLogout();
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      addMessage(data.response, "bot", "text");
      setSidebarRefresh((k) => k + 1);
    } catch (err) {
      addMessage(t("imageError", lang), "bot", "text");
      console.error(err);
    } finally {
      setPending((p) => p - 1);
    }
  }

async function fetchImageUrl(sid, fileName) {
  try {
    const res = await fetch(
      `${API_BASE}/my_images/${sid}/${encodeURIComponent(fileName)}`,
      { headers: { Authorization: `Bearer ${token}` } }
    );
    if (!res.ok) return null;
    return URL.createObjectURL(await res.blob());
  } catch {
    return null;
  }
}

  function handleImageChange(e) {
    const file = e.target.files[0];
    if (file) setPendingImage({ file, url: URL.createObjectURL(file) });
    e.target.value = "";
  }

  async function toggleRecording() {
    if (isRecording) {
      mediaRecorderRef.current.stop();
      setIsRecording(false);
      return;
    }

    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      const recorder = new MediaRecorder(stream);
      audioChunksRef.current = [];

      recorder.ondataavailable = (e) => audioChunksRef.current.push(e.data);

      recorder.onstop = async () => {
        stream.getTracks().forEach((track) => track.stop());
        const audioBlob = new Blob(audioChunksRef.current, { type: "audio/webm" });

        const audioUrl = URL.createObjectURL(audioBlob);
        addMessage(audioUrl, "user", "audio");

        const formData = new FormData();
        formData.append("audio", audioBlob, "voice.webm");
        formData.append("session_id", sessionId);

        setPending((p) => p + 1);
        try {
          const res = await fetch(`${API_BASE}/ask_voice`, {
            method: "POST",
            headers: authHeader(),
            body: formData,
          });
          if (res.status === 401) return handleLogout();
          if (!res.ok) throw new Error(`HTTP ${res.status}`);
          const data = await res.json();
          if (data.transcribed_text) addMessage(data.transcribed_text, "user", "text");
          addMessage(data.response, "bot", "text");
          setSidebarRefresh((k) => k + 1);
        } catch (err) {
          addMessage(t("voiceError", lang), "bot", "text");
          console.error(err);
        } finally {
          setPending((p) => p - 1);
        }
      };

      recorder.start();
      mediaRecorderRef.current = recorder;
      setIsRecording(true);
    } catch (err) {
      alert("Mikrofona erişilemedi: " + err.message);
    }
  }

  function handleSubmit(e) {
    e.preventDefault();
    const text = input.trim();
    if (pendingImage) {
      sendImage(pendingImage.file, text);
      setPendingImage(null);
      setInput("");
      return;
    }
    if (text) sendText(text);
  }

  if (!token) {
    return <AuthScreen apiBase={API_BASE} lang={lang} onAuthSuccess={handleAuthSuccess} />;
  }

  return (
    <div className="app-shell">
      <Sidebar
        apiBase={API_BASE}
        token={token}
        lang={lang}
        currentSessionId={sessionId}
        onSelectSession={handleSelectSession}
        onNewChat={handleNewChat}
        username={username}
        onLogout={handleLogout}refreshKey={sidebarRefresh}
        open={sidebarOpen}
      />
      <div
        className={`sidebar-backdrop ${sidebarOpen ? "show" : ""}`}
        onClick={() => setSidebarOpen(false)}
      />

      <div className="chat-main">
        <div className="chat-topbar">
          <div className="topbar-left">
            <button className="menu-btn" onClick={() => setSidebarOpen(true)} aria-label="Menu">
              ☰
            </button>
            <span className="chat-title">{t("appTitle", lang)}</span>
          </div>
      <div className="topbar-actions">
        <button className="theme-toggle" onClick={toggleTheme}>
      {theme === "light" ? "🌙" : "☀️"}
          </button>
          <button className="lang-toggle" onClick={toggleLang}>
          {lang === "tr" ? "EN" : "TR"}
          </button>
        </div>
      </div>

        <div className="messages">
          {messages.map((m) => (
            <div key={m.id} className={`message ${m.sender}`}>
              {m.type === "audio" ? (
                <audio controls src={m.content} />
              ) : m.type === "image" ? (
                <img src={m.content} alt="" className="message-image" />
              ) : (
                <>
                  {m.content}
                  {m.sender === "bot" && (
                    <button className="speak-button" onClick={() => speak(m.content, m.id)} title={t("micTitle", lang)}>
                      🔊
                    </button>
                  )}
                </>
              )}
            </div>
          ))}
          {pending > 0 && (
            <div className="message bot typing" aria-label={lang === "tr" ? "Düşünüyor" : "Thinking"}>
              <span></span><span></span><span></span>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        {pendingImage && (
          <div className="pending-image">
            <img src={pendingImage.url} alt="" />
            <button type="button" onClick={() => setPendingImage(null)}>✕</button>
          </div>
        )}

        <form className="input-row" onSubmit={handleSubmit}>
          <button type="button" className={`mic-button ${isRecording ? "recording" : ""}`} onClick={toggleRecording}>
            {isRecording ? "⏹" : "🎤"}
          </button>
          <button type="button" className="image-button" onClick={() => fileInputRef.current.click()}>
            📷
          </button>
          <input type="file" accept="image/*" ref={fileInputRef} style={{ display: "none" }} onChange={handleImageChange} />
          <input
            value={input}
            onChange={(e) => setInput(e.target.value)}
            placeholder={isRecording ? (lang === "tr" ? "🔴 Kayıt yapılıyor..." : "🔴 Recording...") : t("placeholder", lang)}
            autoComplete="off"
          />
          <button type="submit">{t("send", lang)}</button>
        </form>
      </div>
    </div>
  );
}