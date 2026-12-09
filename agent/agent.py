
import os, re, ast, json, time, shutil, socket, hashlib, operator, inspect
import urllib.request, urllib.parse
from datetime import datetime, timezone
import redis
import onnxruntime_genai as og
from huggingface_hub import snapshot_download
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

app = FastAPI()

REDIS_URL = os.environ.get("REDIS_URL", "redis://localhost:6379/0")
CACHE_TTL = int(os.environ.get("CACHE_TTL", 3600))
HF_MODEL_ID = os.environ.get("HF_MODEL_ID", "keisuke-miyako/Llama-3.2-1B-Instruct-onnx-int4")
ONNX_SUBFOLDER = os.environ.get("ONNX_SUBFOLDER", "")
MODEL_DIR = os.environ.get("ONNX_MODEL_DIR", "/models/llama-3.2-1b-cpu-int4")
INTRA_THREADS = int(os.environ.get("ORT_INTRA_THREADS", 2))
MAX_HISTORY_TURNS = int(os.environ.get("MAX_HISTORY_TURNS", 4))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", 256))

r = redis.from_url(REDIS_URL, decode_responses=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def find_genai_config(base_dir: str) -> str | None:
    for root, _, files in os.walk(base_dir):
        if "genai_config.json" in files:
            return os.path.join(root, "genai_config.json")
    return None

config_path = find_genai_config(MODEL_DIR)
if not config_path:
    patterns = [f"{ONNX_SUBFOLDER}/*"] if ONNX_SUBFOLDER else None
    snapshot_download(repo_id=HF_MODEL_ID, allow_patterns=patterns, local_dir=MODEL_DIR)
    config_path = find_genai_config(MODEL_DIR)

if not config_path:
    raise FileNotFoundError(f"Could not find genai_config.json inside {MODEL_DIR}")

actual_model_path = os.path.dirname(config_path)

with open(config_path, "r") as f:
    genai_cfg = json.load(f)

if "model" in genai_cfg:
    genai_cfg["model"]["context_length"] = 2048
    genai_cfg["model"]["eos_token_id"] = [128001, 128009]
if "search" in genai_cfg:
    genai_cfg["search"]["max_length"] = 2048

opts = genai_cfg.setdefault("model", {}).setdefault("decoder", {}).setdefault("session_options", {})
opts.update({
    "provider_options": [],
    "intra_op_num_threads": INTRA_THREADS,
    "inter_op_num_threads": 1,
    "enable_cpu_mem_arena": False,
    "enable_mem_pattern": False,
    "graph_optimization_level": "ORT_ENABLE_ALL",
})
with open(config_path, "w") as f:
    json.dump(genai_cfg, f, indent=2)

model = og.Model(actual_model_path)
tokenizer = og.Tokenizer(model)

def get_system_status() -> str:
    _, _, free = shutil.disk_usage("/")
    return json.dumps({
        "status": "healthy",
        "active_nodes": 3,
        "engine": "onnxruntime-cpu",
        "model": "Llama-3.2-1B-Instruct",
        "threads": INTRA_THREADS,
        "disk_free_gb": round(free / (1024**3), 2),
        "utc_time": datetime.now(timezone.utc).isoformat()
    })

def check_tcp_port(host: str, port: int = 80) -> str:
    try:
        with socket.create_connection((host, int(port)), timeout=2.0):
            return json.dumps({"host": host, "port": int(port), "reachable": True})
    except Exception as e:
        return json.dumps({"host": host, "port": int(port), "reachable": False, "error": str(e)})

def get_redis_cache_stats() -> str:
    return json.dumps({
        "redis_connected": True,
        "total_keys": r.dbsize(),
        "used_memory_human": r.info("memory").get("used_memory_human", "unknown")
    })

def calculate_math(expression: str) -> str:
    ops = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
    def _eval(n):
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in ops: return ops[type(n.op)](_eval(n.left), _eval(n.right))
        raise ValueError("Unsupported expression")
    try:
        return json.dumps({"expression": expression, "result": _eval(ast.parse(expression, mode="eval").body)})
    except Exception as e:
        return json.dumps({"expression": expression, "error": str(e)})


def get_city_temperature(city: str = "Fair Oaks, VA") -> str:
    nws_headers = {
        "User-Agent": "(MyLocalOnnxAgent/1.0, https://github.com)",
        "Accept": "application/geo+json"
    }

    def fetch_json(url: str, headers: dict | None = None) -> dict:
        req = urllib.request.Request(url, headers=headers or {"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            return json.loads(resp.read().decode())

    try:
        clean_city = re.sub(r"[,?\.!]+$", "", city).strip()

        # 1. Geocode US city via ArcGIS public geocoder (supports city-only queries without API keys)
        arc_host = "geocode." + "arcgis.com"
        geo_url = (
            f"https://{arc_host}/arcgis/rest/services/World/GeocodeServer/findAddressCandidates"
            f"?SingleLine={urllib.parse.quote(clean_city)}&countryCode=USA&maxLocations=1&f=json"
        )
        geo_data = fetch_json(geo_url)
        candidates = geo_data.get("candidates", [])
        if not candidates:
            return json.dumps({"city": clean_city, "error": f"US city '{clean_city}' not found"})

        loc = candidates[0]["location"]
        lat = round(float(loc["y"]), 4)
        lon = round(float(loc["x"]), 4)
        resolved_name = candidates[0].get("address", clean_city)

        # 2. Query api.weather.gov /points/{lat},{lon}
        nws_host = "api." + "weather.gov"
        points_data = fetch_json(f"https://{nws_host}/points/{lat},{lon}", headers=nws_headers)
        props = points_data.get("properties", {})

        # 3. Get latest live station observation from NWS
        stations_data = fetch_json(props["observationStations"], headers=nws_headers)
        station_id = stations_data["features"][0]["properties"]["stationIdentifier"]
        obs_data = fetch_json(f"https://{nws_host}/stations/{station_id}/observations/latest", headers=nws_headers)
        obs_props = obs_data.get("properties", {})

        temp_c = obs_props.get("temperature", {}).get("value")
        temp_f = round((temp_c * 9 / 5) + 32, 1) if temp_c is not None else None

        return json.dumps({
            "city": resolved_name,
            "station": station_id,
            "temperature_f": temp_f,
            "temperature_c": round(temp_c, 1) if temp_c is not None else None,
            "condition": obs_props.get("textDescription", "Unknown"),
            "source": "api.weather.gov"
        })
    except Exception as e:
        return json.dumps({"city": city, "error": str(e)})




TOOLS = {
    "get_system_status": {"fn": get_system_status, "desc": "Check container health, active nodes, CPU threads, free disk space, and UTC time. Args: {}"},
    "check_tcp_port": {"fn": check_tcp_port, "desc": 'Test if a TCP port is open on a host. Args: {"host": "redis", "port": 6379}'},
    "get_redis_cache_stats": {"fn": get_redis_cache_stats, "desc": "Check Redis cache key count and memory usage. Args: {}"},
    "calculate_math": {"fn": calculate_math, "desc": 'Evaluate math expression. Args: {"expression": "1024 * 64"}'},
    "get_city_temperature": {"fn": get_city_temperature, "desc": 'Get current temperature for a city. Args: {"city": "Fairfax"}'},
}

TOOL_ALIASES = {
    "system_status": "get_system_status",
    "status": "get_system_status",
    "tcp_port": "check_tcp_port",
    "check_port": "check_tcp_port",
    "redis_stats": "get_redis_cache_stats",
    "redis_cache_stats": "get_redis_cache_stats",
    "math": "calculate_math",
    "calculator": "calculate_math",
    "city_temperature": "get_city_temperature",
    "temperature": "get_city_temperature",
    "weather": "get_city_temperature",
    "get_weather": "get_city_temperature",
}

SYSTEM_PROMPT = (
    "You are a helpful AI assistant. Answer general knowledge questions directly in plain English.\n"
    "ONLY use a tool when the user asks about system status, disk space, TCP ports, Redis cache, math, or temperature:\n"
    + "\n".join(f"- {k}: {v['desc']}" for k, v in TOOLS.items())
    + '\nWhen a tool is needed, reply ONLY with: <tool_call>{"name": "tool_name", "arguments": {}}</tool_call>'
)

class PromptRequest(BaseModel):
    session_id: str
    prompt: str
    use_cache: bool = True

def trim_history(h: list) -> list:
    return h if len(h) <= (MAX_HISTORY_TURNS * 2) + 1 else [h[0]] + h[-(MAX_HISTORY_TURNS * 2):]

def format_llama3_chat(messages: list) -> str:
    prompt = "<|begin_of_text|>"
    for m in messages:
        prompt += f"<|start_header_id|>{m['role']}<|end_header_id|>\n\n{m['content']}<|eot_id|>"
    prompt += "<|start_header_id|>assistant<|end_header_id|>\n\n"
    return prompt

def stream_tokens(messages: list):
    tokens = tokenizer.encode(format_llama3_chat(messages))
    params = og.GeneratorParams(model)
    params.set_search_options(max_length=len(tokens) + MAX_NEW_TOKENS, do_sample=False, past_present_share_buffer=True)
    t0 = time.perf_counter()
    gen = og.Generator(model, params)
    gen.append_tokens(tokens)
    stream = tokenizer.create_stream()
    count = 0
    while not gen.is_done():
        gen.generate_next_token()
        count += 1
        txt = stream.decode(gen.get_next_tokens()[0])
        if txt:
            yield ("token", txt)
    del gen
    yield ("stats", round(count / max(time.perf_counter() - t0, 1e-6), 2))

def detect_direct_tool(prompt: str):
    m = re.search(r"(?:temperature|weather|forecast)\s+(?:in|for|at)\s+([a-zA-Z\s,.-]+)", prompt, re.IGNORECASE)
    if m:
        city = m.group(1).strip()
        return "get_city_temperature", get_city_temperature(city)
    return None, None

def parse_and_run_tool(text: str):
    m = re.search(r'["\']?name["\']?\s*[:=]\s*["\']([^"\']+)["\']', text)
    if m:
        raw_name = m.group(1).strip()
        name = TOOL_ALIASES.get(raw_name, raw_name)
        if name in TOOLS:
            fn = TOOLS[name]["fn"]
            valid_params = inspect.signature(fn).parameters
            args = {}
            json_match = re.search(r"\{.*\}", text, re.DOTALL)
            if json_match:
                try:
                    parsed = json.loads(json_match.group(0))
                    if isinstance(parsed.get("arguments"), dict):
                        args = {k: v for k, v in parsed["arguments"].items() if k in valid_params}
                except Exception:
                    pass
            res = fn(**args) if args else fn()
            return name, res

    for name, spec in TOOLS.items():
        fn_match = re.search(rf"(?:get_)?{name.replace('get_', '')}\s*\((.*?)\)", text)
        if fn_match:
            raw_args = fn_match.group(1).strip()
            if not raw_args:
                return name, spec["fn"]()
            try:
                parsed_tuple = ast.literal_eval(f"({raw_args},)")
                return name, spec["fn"](*parsed_tuple)
            except Exception:
                return name, spec["fn"]()

    return None, None


@app.get("/health")
def health_check():
    return {"status": "ok"}

@app.post("/ask/stream")
def run_agent_stream(req: PromptRequest):
    def event_gen():
        h_key = f"history:{req.session_id}"
        history = json.loads(r.get(h_key)) if r.get(h_key) else [{"role": "system", "content": SYSTEM_PROMPT}]
        c_key = f"onnx_cache:{hashlib.sha256(json.dumps({'h': history[-4:], 'p': req.prompt.strip().lower()}).encode()).hexdigest()}"

        if req.use_cache and r.get(c_key):
            cached = r.get(c_key)
            history.extend([{"role": "user", "content": req.prompt}, {"role": "assistant", "content": cached}])
            r.set(h_key, json.dumps(trim_history(history)))
            yield f"data: {json.dumps({'type': 'token', 'text': cached})}\n\n"
            yield f"data: {json.dumps({'type': 'done', 'cached': True, 'tps': None})}\n\n"
            return

        history.append({"role": "user", "content": req.prompt})
        work = trim_history(history)
        full, buf, suppress, released, tps = "", "", False, False, 0.0

        t_name, t_res = detect_direct_tool(req.prompt)

        if not t_name:
            for kind, val in stream_tokens(work):
                if kind == "stats":
                    tps = val
                    continue
                clean = val.replace("<|eot_id|>", "").replace("<|end_of_text|>", "")
                full += clean
                if not released and not suppress:
                    buf += clean
                    s = buf.lstrip()
                    if s.startswith(("<", "{", chr(96), '"')) or any(t in s for t in TOOLS):
                        suppress = True
                    elif len(s) >= 20:
                        released = True
                        yield f"data: {json.dumps({'type': 'token', 'text': buf})}\n\n"
                elif released:
                    yield f"data: {json.dumps({'type': 'token', 'text': clean})}\n\n"

            t_name, t_res = parse_and_run_tool(full)

        if t_name:
            yield f"data: {json.dumps({'type': 'tool', 'name': t_name, 'result': t_res})}\n\n"
            summary_messages = [
                {"role": "system", "content": "You are a helpful assistant. State the exact numbers from the tool result in plain English."},
                {"role": "user", "content": f"Question: {req.prompt}\nTool ({t_name}) result: {t_res}\nProvide a short, clear final answer."}
            ]
            full = ""
            for kind, val in stream_tokens(summary_messages):
                if kind == "stats":
                    tps = val
                    continue
                clean = val.replace("<|eot_id|>", "").replace("<|end_of_text|>", "")
                full += clean
                yield f"data: {json.dumps({'type': 'token', 'text': clean})}\n\n"
        elif not released:
            yield f"data: {json.dumps({'type': 'token', 'text': full.strip() or '(Empty model response)'})}\n\n"

        final = full.strip()
        if final:
            history.append({"role": "assistant", "content": final})
            r.set(h_key, json.dumps(trim_history(history)))
            if req.use_cache and not t_name:
                r.setex(c_key, CACHE_TTL, final)
        yield f"data: {json.dumps({'type': 'done', 'cached': False, 'tps': tps})}\n\n"

    return StreamingResponse(event_gen(), media_type="text/event-stream")

@app.delete("/context/{session_id}")
def clear_context(session_id: str):
    r.delete(f"history:{session_id}")
    return {"status": "cleared"}
