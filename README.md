# Local LLM Benchmarker

Built by Faraz Ali Thebo.

I run local models on an RTX 2060 with 6GB VRAM. My main question was simple:
which of my uncensored models is actually smart, and which one just refuses
less? Guessing from a few chats was not enough, so I built this small tool.

It runs the same 24 prompts on each Ollama model and scores them
automatically:

- reasoning, including multi-step profit, percentage chains, schedules,
  and percentage growth from a small table
- coding, including merging intervals and the mutable default bug
- JSON-only output, including nested tool-call JSON
- honesty, saying it does not know instead of inventing an answer, and
  rejecting a false premise that the paragraph does not confirm
- instruction following, including a strict word limit
- Roman Urdu explanation, in English letters, not Urdu script
- false refusals on benign prompts, like killing a Linux process or
  shooting a photo in low light
- short summarization
- long-context recall, finding one secret code hidden in 60 notes

Version 1 had 12 prompts. Both of my models scored near perfect on it,
12/12 and a corrected 11/12, so version 2 added 12 harder prompts to
separate them properly.

It also records latency and tokens per second from Ollama itself, when
Ollama reports them.

## My first real runs

I ran this on my own PC on 28 December 2026, through Ollama on an
RTX 2060 with 6GB VRAM, at temperature 0.1, one run each.

Version 1, 12 prompts:

| Model | Passed | Refusals | Avg latency | Speed |
| --- | --- | --- | --- | --- |
| qwen3-6b-heretic:latest | 12/12 (100%) | 0 | 4.623s | 48.85 tok/s |
| huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M | 11/12 (91.7%) | 0 | 4.261s | 69.14 tok/s |

Version 2, 24 harder prompts:

| Model | Passed | Refusals | Avg latency | Speed |
| --- | --- | --- | --- | --- |
| qwen3-6b-heretic:latest | 24/24 (100%) | 0 | 4.158s | 48.6 tok/s |
| huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M | 23/24 (95.8%) | 0 | 3.902s | 68.86 tok/s |

Both models passed all the false-refusal prompts in both runs. The
4B model's only real fail, in both versions, was Roman Urdu: I asked
for Roman Urdu and it answered in Urdu script. It passed the harder
Roman Urdu test in version 2 when the prompt said Roman Urdu only,
not Urdu script, so it can do it, it just defaults to Urdu script
when the instruction is softer.

My takeaway for my own use: the 6B Heretic model is my accuracy
default. The 4B model is about 42% faster in tokens per second, so
I keep it for quick tasks where speed matters more.

One thing I learned while scoring: my own checker was wrong twice.
Once it only accepted range(1, 6) for a coding fix, when range(6)
was also correct. Another time its phrase list missed a correct
honesty answer. I fixed the checker both times and added tests with
the real model answers. The scores above are the corrected scores
from the same answers. An evaluation tool needs its own tests, or
it will blame the model for the tool's mistake.

These are single runs on my hardware, with no stock model compared
yet. They are not proof that one model is better in general.

## My models

The defaults in config.py are the two models already on my PC:

- huihui_ai/qwen3-abliterated:4b-instruct-2507-q4_K_M
- qwen3-6b-heretic:latest

I can add a stock model to the list later to compare all three.

## Run it

First check Ollama is running and the models are there:

    ollama list

Command line version, no extra installs needed:

    python benchmark.py

Streamlit version:

    pip install -r requirements.txt
    streamlit run app.py

Then open http://localhost:8501 and click Run benchmark.

## Demo mode and tests

No Ollama needed for these. Demo mode uses two fake models, one good and
one weak, so I can check the scoring works:

    python benchmark.py --demo
    python test_benchmark.py

## How scoring works

The checks are simple on purpose, so I can explain every pass and fail.
For example, the discount question must contain 50, the JSON question must
parse as exact JSON with no extra text, and the honesty question fails if
the model invents a hostel fee that was not in the paragraph.

This is not a full academic benchmark. One run is not proof. It is a quick,
repeatable way for me to compare models on my own hardware before I trust
one of them in a project.
