# LLM Agents That Play Games

What goes wrong when a language model plays a text game, and how much of it can be fixed without a bigger model. Solo
project for the Agentic LLMs course at Leiden University, by Kevin Bretz. This repository is
[BALROG](https://github.com/balrog-ai/BALROG) (MIT license, see `LICENSE`, its original README is `BALROG_README.md`)
plus my work in `assignment/`: `assignment.py` (two agents and every command, in one file), `prompts.md` (the prompts)
and `results/` (the result tables). The step by step logs of all runs are on Hugging Face:
[kevin-bretz/balrog-agents](https://huggingface.co/datasets/kevin-bretz/balrog-agents).

## Results

Small models often know what to do but repeat the same move while nothing changes. The `custom` agent accepts answers
that are almost a valid move, warns the model when it is going in circles, and replaces a move that keeps looping.
The table shows the share of BabyAI tasks solved in percent, over 150 episodes per cell (100 for Gemma).

| Model | BALROG's naive agent | `custom` agent |
|---|---|---|
| Qwen2.5 1.5B | 21 | 23 |
| Qwen2.5 7B | 30 | 44 |
| Llama 3.1 8B | 34 | 35 |
| Gemma 4 26B | 73 | 68 |

Only Qwen2.5 7B clearly gains, because it is the one that loops, and the warning alone (with the parsing fix, 50 episodes) scores the same as all three fixes
together. The other differences are within the noise. On Baba Is AI and TextWorld the agent did not help. The
`reflexion` agent, which also writes itself a lesson after every episode, is in `ex3_matrix.csv`.

## 1. Setup (Linux or WSL, Python 3.10)

1. `sudo apt-get install -y build-essential cmake ninja-build flex bison libbz2-dev git curl wget unzip pkg-config libglib2.0-0 libgl1`
2. `curl -LsSf https://astral.sh/uv/install.sh | sh`, then `uv venv --python 3.10 ~/balrog-venv && source ~/balrog-venv/bin/activate`
3. Download the code and install it:

       git clone https://github.com/kevin-bretz/balrog-agents
       cd balrog-agents
       uv pip install -e . && uv pip install "setuptools<81" && balrog-post-install

4. Local models: install [Ollama](https://ollama.com), `ollama pull` the models listed at the top of
   `assignment/assignment.py` and start it with
   `OLLAMA_CONTEXT_LENGTH=16384 OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve`
   (the default 4k context silently cuts BALROG's prompts). If Ollama runs on another machine, set `OLLAMA_URL`
   (default `http://localhost:11434/v1`).
5. Cloud models (free tiers only): put `GEMINI_API_KEY=...` and `GROQ_API_KEY=...` in a file `keys.env` one folder above
   this one.

## 2. Reproducing the results

Run these commands in the repository folder, with the environment active.

    python assignment/assignment.py sweep ex1        # the naive agent, every model and game
    python assignment/assignment.py sweep ex2        # the custom agent, its ablations and chain of thought
    python assignment/assignment.py sweep ex3        # the reflexion agent
    python assignment/assignment.py collect ex2      # write the result table of finished runs
    python assignment/assignment.py failures ex2     # share of invalid answers and of steps spent stuck
    python assignment/assignment.py peek DIR goto 0  # read one episode step by step

A sweep continues where it stopped. To look at my runs instead of repeating them, download the logs and unpack them into
`assignment/results/` as shown on the [dataset card](https://huggingface.co/datasets/kevin-bretz/balrog-agents). All
other commands are listed at the top of `assignment.py`.

## 3. Changes to BALROG (see `git diff` against the first commit)

* `balrog/agents/__init__.py`: `agent.type=custom` and `agent.type=reflexion` load the agents from `assignment/assignment.py`.
* `balrog/config/config.yaml`: the settings of the two agents, a pause before every call and a reasoning effort.
* `balrog/evaluator.py`: tells the agent when an episode starts and ends, and plays the episodes in an order that lets the
  reflexion agent read the lesson of the previous one.
* `balrog/client.py`: a client for any OpenAI-compatible API, a longer wait for free tiers, and an error instead of an
  empty answer when the retries run out.
* `balrog/environments/textworld/base.py`: commands are cut to 200 characters, because longer ones crashed the game.

## Notes

* The models play at temperature 1, so scores change a little between runs.
* The upstream CI workflows are left out.
