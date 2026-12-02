"""Exercise official EDA tools without an LLM; explicitly not an agent analysis."""
from pathlib import Path
import importlib.metadata as metadata
import sys
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import save_json
from src.agentic import readiness


def main():
    from ai_data_science_team.ds_agents import EDAToolsAgent
    from ai_data_science_team.tools.eda import explain_data, describe_dataset, visualize_missing
    raw = pd.read_csv(ROOT / "data/raw/climate/DailyDelhiClimateTrain.csv")
    summary = explain_data.func(data_raw=raw.to_dict(), n_sample=3, skip_stats=False)
    content, artifact = describe_dataset.func(data_raw=raw.to_dict())
    plot_content, plot_artifacts = visualize_missing.func(data_raw=raw.to_dict())
    assert summary and artifact["describe_df"] and set(plot_artifacts) == {"matrix_plot", "bar_plot", "heatmap_plot"}
    save_json({"framework_import": "passed", "framework_version": metadata.version("ai-data-science-team"),
               "official_tools_smoke_check": "passed", "readiness": readiness(),
               "genuine_agent_analysis": "not_executed_by_this_check",
               "note": "This calls official tool functions directly to validate dependencies. It is not an LLM agent run."},
              ROOT / "docs/agent_setup_validation.json")
    print("Framework import and three official EDA tools passed. No LLM was invoked; this is not Part 2 analysis completion.")


if __name__ == "__main__":
    main()
