"""Real AI Data Science Team EDA integration, with no simulated success path."""
from pathlib import Path
import importlib.metadata as metadata
import importlib.util
import json
import os
import traceback
from datetime import datetime, timezone
import base64
import re
import numpy as np
import pandas as pd
from src.common import ROOT, SEED, save_json, file_hash

PROMPTS = {
    "airbnb": """Investigate the supplied sample of original 2019 NYC Airbnb listings.
Use explain_data, describe_dataset and visualize_missing to inspect the actual data.
Report observed sample size, types, ranges, skew and missingness; inspect advertised
price, minimum nights, reviews, room type and neighborhood groups. Distinguish missing
reviews for zero-review listings from other missingness. Propose cleaning rules,
imputation and useful plots, but do not alter the source data. Identify possible
anomalies without asserting expensive listings are errors. Discuss advertised price
versus realized revenue and host-grouped evaluation. Cite the tool evidence for every
numeric statement. Clearly state sampling limits and distinguish findings from advice.
Do not run web servers or call generate_dtale_report. Do not invent plot results.""",
    "climate": """Explore this original historical Delhi daily climate dataset with
explain_data, describe_dataset and visualize_missing. Inspect date coverage, types,
duplicates, missingness and numeric ranges; explicitly report suspicious pressure
extremes and distinguish invalid values from seasonal extremes. Propose time-series
visualizations, calendar integrity checks and safe imputation. Explain that next-day
temperature prediction requires shifted lags and shifted rolling windows, chronological
validation and a persistence baseline. Do not use current-day weather as predictors.
Do not alter the source or invent calculated seasonality/autocorrelation statistics.
Cite tool evidence for numeric statements. Do not start web servers or call
generate_dtale_report. Distinguish observations, hypotheses and recommendations.""",
}


def readiness():
    # Deliberately small dotenv subset: literal KEY=value, no execution/interpolation.
    # Never print values or persist secrets in notebook output.
    local = ROOT / ".env.local"
    allowed = {"OPENAI_API_KEY", "OPENAI_BASE_URL", "EDA_PROVIDER", "EDA_MODEL", "OLLAMA_BASE_URL"}
    if local.exists():
        for line in local.read_text(encoding="utf-8-sig").splitlines():
            if line.strip().startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip("\"'")
            if key in allowed and value:
                os.environ.setdefault(key, value)
    provider = os.environ.get("EDA_PROVIDER", "openai").lower()
    configured = bool(os.environ.get("OPENAI_API_KEY")) if provider == "openai" else provider == "ollama"
    return {"provider": provider, "provider_configured": configured,
            "framework_installed": importlib.util.find_spec("ai_data_science_team") is not None,
            "model": os.environ.get("EDA_MODEL", "gpt-4.1-mini" if provider == "openai" else "llama3.1:8b")}


def json_safe(value):
    if hasattr(value, "model_dump"):
        return json_safe(value.model_dump())
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def save_tool_plots(artifacts, folder):
    """Materialize only PNG artifacts actually returned by agent tools."""
    paths = []
    def visit(value, prefix=""):
        if not isinstance(value, dict):
            return
        for key, child in value.items():
            name = f"{prefix}_{key}".strip("_")
            if isinstance(child, dict):
                visit(child, name)
            elif key in {"matrix_plot", "bar_plot", "heatmap_plot"} and isinstance(child, str):
                payload = base64.b64decode(child, validate=True)
                if payload.startswith(b"\x89PNG\r\n\x1a\n"):
                    path = folder / "tool_plots" / (re.sub(r"[^A-Za-z0-9_-]", "_", name) + ".png")
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(payload)
                    paths.append(path.name)
    visit(artifacts)
    return paths


def run_all(output):
    state = readiness()
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    statuses = []
    # Clear stale status/report files if a new run is not actually successful.
    for dataset in PROMPTS:
        folder = output / dataset
        folder.mkdir(parents=True, exist_ok=True)
        if not state["provider_configured"]:
            result = {"dataset": dataset, "status": "pending_provider", "reason": "Configure OPENAI_API_KEY or a tool-capable Ollama model; genuine agent has not run."}
        elif not state["framework_installed"]:
            result = {"dataset": dataset, "status": "pending_dependencies", "reason": "Install Part 2/requirements-agent.txt in its separate environment."}
        else:
            result = run_dataset(dataset, folder, state)
        save_json(result, folder / "status.json")
        statuses.append(result)
    save_json({"readiness": state, "datasets": statuses, "utc": datetime.now(timezone.utc).isoformat()}, output / "run_status.json")
    return statuses


def run_dataset(dataset, folder, state):
    try:
        from ai_data_science_team.ds_agents import EDAToolsAgent
        if state["provider"] == "ollama":
            from langchain_ollama import ChatOllama
            llm = ChatOllama(model=state["model"], temperature=0,
                             base_url=os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434"))
        elif state["provider"] == "openai":
            from langchain_openai import ChatOpenAI
            kwargs = {"model": state["model"], "temperature": 0, "timeout": 120, "max_retries": 1}
            if os.environ.get("OPENAI_BASE_URL"):
                kwargs["base_url"] = os.environ["OPENAI_BASE_URL"]
            llm = ChatOpenAI(**kwargs)
        else:
            raise ValueError(f"Unknown EDA_PROVIDER {state['provider']}")
        if dataset == "airbnb":
            source = ROOT / "data/raw/airbnb/AB_NYC_2019.csv"
            raw = pd.read_csv(source)
            sample = raw.sample(min(3000, len(raw)), random_state=SEED)
            sample[["id"]].to_csv(folder / "sample_listing_ids.csv", index=False)
            data = sample.drop(columns=["id", "host_id", "host_name", "name"])
        else:
            source = ROOT / "data/raw/climate/DailyDelhiClimateTrain.csv"
            raw = pd.read_csv(source)
            data = raw.copy()
        prompt = PROMPTS[dataset]
        (folder / "prompt.txt").write_text(prompt, encoding="utf-8")
        save_json({"provider": state["provider"], "model": state["model"], "seed": SEED,
                   "framework_version": metadata.version("ai-data-science-team"),
                   "source_sha256": file_hash(source), "source_rows": len(raw), "agent_rows": len(data)}, folder / "provenance.json")
        agent = EDAToolsAgent(model=llm, invoke_react_agent_kwargs={"recursion_limit": 25}, log_tool_calls=True)
        agent.invoke_agent(data_raw=data, user_instructions=prompt)
        calls = json_safe(agent.get_tool_calls())
        # Upstream's GraphState omits the internal_messages field, so LangGraph
        # can discard it even though the getter expects it. The messages channel
        # retains the actual AI/tool exchange; use that real evidence as fallback.
        try:
            internal_messages = agent.get_internal_messages()
            message_source = "get_internal_messages"
        except KeyError:
            internal_messages = agent.response.get("messages", [])
            message_source = "response.messages (upstream state-schema compatibility fallback)"
        messages = json_safe(internal_messages)
        artifacts = json_safe(agent.get_artifacts())
        report = agent.get_ai_message()
        save_json(calls, folder / "tool_calls.json")
        save_json(messages, folder / "messages.json")
        save_json(artifacts, folder / "artifacts.json")
        plot_files = save_tool_plots(artifacts, folder)
        (folder / "agent_report.md").write_text(str(report), encoding="utf-8")
        if not calls or not artifacts or not report:
            raise RuntimeError("Agent returned incomplete execution evidence")
        def tool_failed(message):
            if not isinstance(message, dict):
                return False
            return message.get("type") == "tool" and (message.get("status") == "error" or str(message.get("content", "")).startswith("Error:"))
        if any(tool_failed(m) for m in messages):
            raise RuntimeError("Agent tool error remains; review messages.json and rerun")
        stale_error = folder / "error.txt"
        if stale_error.exists():
            stale_error.unlink()
        return {"dataset": dataset, "status": "completed", "model": state["model"], "agent_rows": len(data), "tool_plots": plot_files, "message_source": message_source}
    except Exception as exc:
        (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return {"dataset": dataset, "status": "failed", "error": str(exc)}
