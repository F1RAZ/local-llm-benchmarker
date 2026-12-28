import json

import streamlit as st

from benchmark import TEST_CASES, ollama_online, run_benchmark, summarize
from config import DEFAULT_MODELS

st.set_page_config(page_title="Local LLM Benchmarker", layout="wide")
st.title("Local LLM Benchmarker")
st.write(
    "I built this to compare my local Ollama models on the same prompts, "
    "so I can see which one is accurate, which one refuses benign prompts, "
    "and which one is faster on my RTX 2060."
)

with st.sidebar:
    st.subheader("Models")
    available = ollama_online()
    if available is None:
        st.warning("Ollama offline. Start Ollama, or use demo mode below.")
    else:
        st.success("Ollama online")
        st.write("Installed: " + (", ".join(available) if available else "none"))
    model_text = st.text_area(
        "One model name per line",
        value="\n".join(DEFAULT_MODELS),
        height=90,
    )
    demo = st.checkbox("Demo mode (fake models, no Ollama needed)")
    st.write("Tests: %s prompts" % len(TEST_CASES))
    st.write("Categories: reasoning, data, coding, tool JSON, long context, honesty, instruction, Roman Urdu, false refusal, summary")

models = [line.strip() for line in model_text.splitlines() if line.strip()]
if demo:
    models = ["demo-good", "demo-weak"]

if st.button("Run benchmark", type="primary"):
    if not models:
        st.error("Add at least one model name.")
    else:
        progress_box = st.empty()

        def progress(model, test_id):
            progress_box.write("Running %s on %s" % (model, test_id))

        with st.spinner("Running the same prompts on each model..."):
            results = run_benchmark(models, demo=demo, progress=progress)
        progress_box.empty()
        summary = summarize(results)

        st.subheader("Summary")
        st.dataframe(
            [
                {
                    "Model": entry["model"],
                    "Passed": "%s/%s" % (entry["passed"], entry["total"]),
                    "Score %": entry["score_percent"],
                    "Refusals": entry["refusals"],
                    "Avg latency (s)": entry["avg_latency_sec"],
                    "Avg tok/s": entry["avg_tokens_per_sec"],
                }
                for entry in summary
            ],
            use_container_width=True,
        )
        st.bar_chart({entry["model"]: entry["score_percent"] for entry in summary})

        if summary:
            winner = summary[0]
            st.success(
                "Winner on this run: %s with %s%% (%s/%s). "
                "Check the failed answers below before deciding, one run is not proof."
                % (winner["model"], winner["score_percent"], winner["passed"], winner["total"])
            )

        st.subheader("Every answer")
        for row in results:
            label = "%s | %s | %s" % (
                row["model"],
                row["test_id"],
                "PASS" if row["passed"] else "FAIL",
            )
            with st.expander(label):
                st.write("Category: " + row["category"])
                st.write("Check: " + row["reason"])
                st.write("Latency: %ss, speed: %s tok/s, refused: %s" % (
                    row["latency_sec"], row["tokens_per_sec"], row["refused"],
                ))
                st.markdown("**Prompt**")
                st.write(row["prompt"])
                st.markdown("**Response**")
                st.write(row["response"] or "(empty)")

        st.download_button(
            "Download results.json",
            data=json.dumps({"summary": summary, "results": results}, indent=2),
            file_name="results.json",
            mime="application/json",
        )
else:
    st.info("Pick your models in the sidebar, then run the benchmark. Try demo mode first if Ollama is off.")
