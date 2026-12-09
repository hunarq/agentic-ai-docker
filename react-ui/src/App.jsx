import React, { useState, useRef } from "react";

const EXPECTED_USER = import.meta.env.VITE_UI_USERNAME || "admin";
const EXPECTED_PASS = import.meta.env.VITE_UI_PASSWORD || "password";

export default function App() {
  const [authed, setAuthed] = useState(false);
  const [user, setUser] = useState("");
  const [pass, setPass] = useState("");
  const [loginErr, setLoginErr] = useState("");

  const [sessionId, setSessionId] = useState(() => crypto.randomUUID());
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [useCache, setUseCache] = useState(true);
  const [loading, setLoading] = useState(false);
  const abortRef = useRef(null);

  const handleLogin = (e) => {
    e.preventDefault();
    if (user.trim() === EXPECTED_USER && pass === EXPECTED_PASS) {
      setAuthed(true);
      setLoginErr("");
    } else {
      setLoginErr("Invalid username or password");
    }
  };

  const clearContext = async () => {
    await fetch(`/api/context/${sessionId}`, { method: "DELETE" }).catch(() => {});
    setMessages([]);
    setSessionId(crypto.randomUUID());
  };

  const sendPrompt = async (e) => {
    e.preventDefault();
    if (!input.trim() || loading) return;

    const promptText = input.trim();
    setInput("");
    setLoading(true);

    setMessages((prev) => [
      ...prev,
      { role: "user", content: promptText },
      { role: "assistant", content: "", tool: null, caption: "" },
    ]);

    try {
      const res = await fetch("/api/ask/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          session_id: sessionId,
          prompt: promptText,
          use_cache: useCache,
        }),
      });

      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        const lines = buffer.split("\n");
        buffer = lines.pop() || "";

        for (const line of lines) {
          if (!line.startsWith("data: ")) continue;
          const evt = JSON.parse(line.slice(6));

          setMessages((prev) => {
            const updated = [...prev];
            const last = { ...updated[updated.length - 1] };

            if (evt.type === "tool") {
              last.tool = { name: evt.name, result: evt.result };
            } else if (evt.type === "token") {
              last.content += evt.text;
            } else if (evt.type === "done") {
              last.caption = evt.cached
                ? "⚡ Served from Redis cache"
                : evt.tps
                ? `🚀 ONNX CPU: ${evt.tps} tokens/sec`
                : "";
            }
            updated[updated.length - 1] = last;
            return updated;
          });
        }
      }
    } catch (err) {
      setMessages((prev) => {
        const updated = [...prev];
        updated[updated.length - 1].content = `Error: ${err.message}`;
        return updated;
      });
    } finally {
      setLoading(false);
    }
  };

  if (!authed) {
    return (
      <div style={{ maxWidth: 360, margin: "120px auto", padding: 24, background: "#1e293b", borderRadius: 12 }}>
        <h2 style={{ marginTop: 0 }}>🔒 Agent Login</h2>
        <form onSubmit={handleLogin} style={{ display: "flex", flexDirection: "column", gap: 12 }}>
          <input placeholder="Username" value={user} onChange={(e) => setUser(e.target.value)} style={inputStyle} />
          <input type="password" placeholder="Password" value={pass} onChange={(e) => setPass(e.target.value)} style={inputStyle} />
          {loginErr && <div style={{ color: "#f87171", fontSize: 14 }}>{loginErr}</div>}
          <button type="submit" style={btnStyle}>Sign In</button>
        </form>
      </div>
    );
  }

  return (
    <div style={{ maxWidth: 760, margin: "0 auto", padding: 24, display: "flex", flexDirection: "column", height: "92vh" }}>
      <header style={{ display: "flex", justifyContent: "space-between", alignItems: "center", borderBottom: "1px solid #334155", paddingBottom: 12 }}>
        <h2 style={{ margin: 0 }}>⚛️ React + ONNX Streaming Agent</h2>
        <div style={{ display: "flex", gap: 12, alignItems: "center" }}>
          <label style={{ fontSize: 14 }}>
            <input type="checkbox" checked={useCache} onChange={(e) => setUseCache(e.target.checked)} /> Cache
          </label>
          <button onClick={clearContext} style={secBtnStyle}>Clear Context</button>
          <button onClick={() => setAuthed(false)} style={secBtnStyle}>Logout</button>
        </div>
      </header>

      <div style={{ flex: 1, overflowY: "auto", padding: "16px 0", display: "flex", flexDirection: "column", gap: 14 }}>
        {messages.map((m, i) => (
          <div key={i} style={{ alignSelf: m.role === "user" ? "flex-end" : "flex-start", maxWidth: "80%", background: m.role === "user" ? "#2563eb" : "#1e293b", padding: "12px 16px", borderRadius: 10 }}>
            {m.tool && (
              <details style={{ marginBottom: 8, background: "#0f172a", padding: 8, borderRadius: 6, fontSize: 13 }}>
                <summary>🛠️ Tool: <code>{m.tool.name}</code></summary>
                <pre style={{ overflowX: "auto", margin: "6px 0 0" }}>{m.tool.result}</pre>
              </details>
            )}
            <div style={{ whiteSpace: "pre-wrap", lineHeight: 1.5 }}>{m.content || (loading && i === messages.length - 1 ? "Thinking..." : "")}</div>
            {m.caption && <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 6 }}>{m.caption}</div>}
          </div>
        ))}
      </div>

      <form onSubmit={sendPrompt} style={{ display: "flex", gap: 8 }}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="Ask the agent (e.g., Check system status)..."
          style={{ ...inputStyle, flex: 1 }}
        />
        <button type="submit" disabled={loading} style={btnStyle}>{loading ? "..." : "Send"}</button>
      </form>
    </div>
  );
}

const inputStyle = { padding: "10px 12px", borderRadius: 8, border: "1px solid #334155", background: "#0f172a", color: "#f8fafc", fontSize: 15 };
const btnStyle = { padding: "10px 18px", borderRadius: 8, border: "none", background: "#3b82f6", color: "white", fontWeight: 600, cursor: "pointer" };
const secBtnStyle = { padding: "6px 12px", borderRadius: 6, border: "1px solid #475569", background: "transparent", color: "#cbd5e1", cursor: "pointer" };
