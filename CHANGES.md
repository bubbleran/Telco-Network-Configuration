# Required Changes for Telco Network Configuration Blueprint

This document lists all changes needed to run the blueprint with current library versions (as of February 2026).

## 1. Package Version Pin — `langgraph-prebuilt`

**Problem:** `langgraph==0.4.1` is incompatible with the latest `langgraph-prebuilt` (0.5.1+), which uses `input_schema` in `StateGraph.add_node()` — a parameter not supported in langgraph 0.4.1.

**File:** `requirements.txt`

**Fix:** Pin `langgraph-prebuilt<0.5`:

```txt
langgraph-prebuilt==0.2.3
```

---

## 2. Recursion Limit Increase

**Problem:** The default LangGraph recursion limit of 25 is too low for the multi-step agent workflows. The agents exhaust it before completing, especially when retrying failed tool calls.

### Fix in `telco_planner_ui.py` (line 534)

```python
# Before
for s in graph.stream(new_state, subgraphs=True):

# After
for s in graph.stream(new_state, subgraphs=True, config={"recursion_limit": 100}):
```

### Fix in `agentic_llm_workflow/agents.py`

Add `config={"recursion_limit": 100}` to all 36 `llm_agent.invoke()` calls. For example:

```python
# Before
llm_response = llm_agent.invoke({"messages": prompt})

# After
llm_response = llm_agent.invoke({"messages": prompt}, config={"recursion_limit": 100})
```

---

## 3. NVIDIA API Tool-Calling Bug Workaround (Historical SQL)

**Problem:** The NVIDIA API endpoint for `meta/llama-3.1-70b-instruct` silently truncates tool call arguments that contain single-quoted strings. For example, SQL like:

```sql
SELECT * FROM kpis WHERE Parameter = 'P0 Nominal'
```

gets truncated to:

```sql
SELECT * FROM kpis WHERE Parameter =
```

This causes an `OperationalError('incomplete input')` followed by an infinite retry loop that eventually hits the recursion limit. The bug was confirmed by testing the raw API:

- **Without tool calling:** The model generates complete SQL with single quotes — works perfectly.
- **With tool calling + numeric values only:** Works fine.
- **With tool calling + single-quoted strings:** Always truncated.

This affects all 5 config agent `prompt2` blocks that query the historical `kpis` table (parameters: `p0_nominal`, `dl_carrierBandwidth`, `ul_carrierBandwidth`, `att_tx`, `att_rx`).

### Fix — Add helper function in `agentic_llm_workflow/agents.py`

```python
import re

def _llm_sql(llm, prompt, db_type="historical"):
    """
    Generates SQL via the LLM as plain text (not tool calling) and executes it.
    This avoids an NVIDIA API bug where tool call arguments containing
    single-quoted strings are silently truncated.
    """
    sql_prompt = (
        prompt
        + "\n\nIMPORTANT: Do NOT call any tools. Respond with ONLY the raw SQL query, "
        "no explanation, no markdown fences, no prefixes."
    )
    response = llm.invoke([HumanMessage(content=sql_prompt)])
    sql = response.content.strip()
    sql = re.sub(r"^```\w*\n?", "", sql)
    sql = re.sub(r"\n?```$", "", sql)
    sql = sql.strip().rstrip(";")

    if db_type == "historical":
        return execute_historical_sql.invoke(sql)
    else:
        return execute_xapp_sql.invoke(sql)
```

### Fix — Replace all 5 config agent `prompt2` blocks

Change from using `llm_agent.invoke()` (which uses tool calling) to `_llm_sql()` (which uses plain text generation). The prompts stay the same — the LLM still generates SQL dynamically. Only the tool-calling instructions are removed from the prompt text since the LLM now outputs raw SQL.

**Example (p0_nominal):**

```python
# Before
prompt2 = f''' Your task is to create a SQL query, execute it using the execute_historical_sql tool ...
    ...
    If your first call gets error, make sure to rerun with full SQL again ...'''

llm_response = llm_agent.invoke({"messages": prompt2}, config={"recursion_limit": 100})
average_kpis_df = llm_response["messages"][-2].content if hasattr(...) else None

# After
prompt2 = f''' Your task is to create a SQL query.
    There is a table called "kpis" with columns "Parameter", "Value", "snr", "bitrate_DL". \
    Write an SQL query which does the following:
        1. Filter rows where "Parameter" value is "P0 Nominal".
        2. Find average of "bitrate_DL" and "snr", FOR EACH of these distinct "Value" separately: {config['p0_nominal_values']}.
    The SQL query should return me these columns in the given order: "p0_nominal", "Average_of_bitrate_DL", "Average_of_snr".
    Also add filter to remove the rows where "snr" and "bitrate_DL" values are 0.'''

average_kpis_df = _llm_sql(llm, prompt2, db_type="historical")
```

The same pattern applies to all 5 parameters. The monitoring and validation agent SQL blocks (which use `execute_xapp_sql` on the `MAC_UE` table with numeric-only columns) are not affected by this bug and do not need changes.

### Alternative Fix — Use `meta/llama-3.3-70b-instruct`

Switching the model to `meta/llama-3.3-70b-instruct` also resolves the tool-calling truncation bug. However, this model may produce different reasoning quality for the weighted average calculations, so thorough testing is recommended if taking this route.

---

## 4. `calc_weighted_average` Tool Type Validation

**Problem:** The LLM sometimes passes the dataframe as a string representation instead of a proper dict, and `current_param_value` as a float instead of int. Pydantic validation rejects these before the function body runs, causing a validation error.

**File:** `agentic_llm_workflow/tools.py`

### Fix — Update type annotations

```python
# Before
@tool
def calc_weighted_average(
    df: Annotated[dict, "Input DataFrame (in dict format)"],
    weight1: Annotated[float, "Weight for column index 1"],
    weight2: Annotated[float, "Weight for column index 2"],
    current_param_value: Annotated[int, "Value to match in the first column (used as pivot)"]
):

# After
@tool
def calc_weighted_average(
    df: Annotated[Union[dict, str], "Input DataFrame (in dict format or string representation)"],
    weight1: Annotated[float, "Weight for column index 1"],
    weight2: Annotated[float, "Weight for column index 2"],
    current_param_value: Annotated[Union[int, float], "Value to match in the first column (used as pivot)"]
):
```

### Fix — Handle string input in function body

```python
    # Add before pd.DataFrame(df):
    if isinstance(df, str):
        import ast
        df = ast.literal_eval(df)
    df = pd.DataFrame(df)
```

---

## 5. Config Changes — `config.yaml`

| Setting | Original | New | Reason |
|---------|----------|-----|--------|
| `llm_max_tokens` | `1024` | `4096` | Prevents output truncation in complex tool calls |

---

## 6. inotify Watch Limit (Runtime)

**Problem:** Streamlit's file watcher crashes with `OSError: inotify watch limit reached` on systems with many watched files.

**Fix (Option A):** Increase the system limit:

```bash
sudo sysctl fs.inotify.max_user_watches=524288
```

**Fix (Option B):** Launch with the file watcher disabled:

```bash
streamlit run telco_planner_ui.py --server.fileWatcherType none
```

---

## Summary

| # | Change | Severity | Files Affected |
|---|--------|----------|----------------|
| 1 | Pin `langgraph-prebuilt==0.2.3` | **Blocker** — app won't start | `requirements.txt` |
| 2 | Increase recursion limit to 100 | **Blocker** — agents fail | `telco_planner_ui.py`, `agents.py` |
| 3 | Workaround for NVIDIA API tool-calling bug | **Blocker** — SQL generation fails | `agents.py` |
| 4 | Accept `str`/`float` types in `calc_weighted_average` | **Blocker** — weighted average fails | `tools.py` |
| 5 | Increase `llm_max_tokens` to 4096 | **Recommended** | `config.yaml` |
| 6 | Fix inotify watch limit | **Environment** | Runtime / launch command |
