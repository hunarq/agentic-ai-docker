# Self-Hosted AI Agent (ONNX Runtime + Redis + React)

A lightweight, local AI agent stack built with **ONNX Runtime GenAI**, **FastAPI**, **Redis**, and **React + Nginx**. Runs a 4-bit quantized Small Language Model locally on CPU with real-time token streaming and live external API tools—no cloud LLM APIs or GPUs required.

## Architecture

```text
[React + Nginx UI (:3000)] ◄── SSE Stream ──► [FastAPI + ONNX Runtime (:8000)] ◄──► [Redis]
```

* **`agent`:** Runs `Llama-3.2-1B-Instruct-onnx-int4` locally on CPU, executes custom Python tools, and streams tokens via Server-Sent Events (SSE).
* **`redis`:** Stores sliding-window conversation history per session and caches repeated responses.
* **`react-ui`:** Login-gated React frontend served by Nginx (reverse-proxying `/api/` to `agent`) with live token streaming and collapsible tool outputs.

## Project Structure

```text
.
├── compose.yaml
├── .env
├── models/                 # Auto-downloaded ONNX model weights
├── agent/
│   ├── Dockerfile
│   ├── requirements.txt
│   └── agent.py
└── react-ui/
    ├── Dockerfile
    ├── nginx.conf
    ├── package.json
    ├── index.html
    └── src/
        ├── main.jsx
        └── App.jsx
```

## Built-In Tools

* **`get_city_temperature(city)`** – Live US city temperature & conditions via `api.weather.gov`
* **`get_system_status()`** – Container health, CPU threads, free disk space, and UTC time
* **`check_tcp_port(host, port)`** – TCP port reachability checks across services
* **`get_redis_cache_stats()`** – Active Redis key count and memory usage
* **`calculate_math(expression)`** – Safe arithmetic evaluation

## Quick Start

### 1. Create `.env`
```bash
cat << 'EOF' > .env
UI_USERNAME=admin
UI_PASSWORD=ChangeMe123
EOF
```

### 2. Build & Run
```bash
docker compose up --build -d
```
*(First boot automatically downloads the INT4 ONNX model weights into `./models`.)*

### 3. Open the React UI
Wait until `docker compose ps` shows `agent` as `healthy`, then open **`http://localhost:3000`** and log in with your `.env` credentials.

## Useful Commands

```bash
# Check service health
docker compose ps

# View model loading & inference logs
docker compose logs -f agent

# Clear Redis chat history and cache
docker compose exec redis redis-cli FLUSHALL

# Stop the stack
docker compose down
```
