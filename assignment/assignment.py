"""
Reasoning agents in BALROG, all of the project code in one file:

  * the two agents, loaded by BALROG through balrog/agents/__init__.py:
        agent.type=custom      CustomAgent    (exercise 2: the naive agent plus three switchable harness fixes)
        agent.type=reflexion   ReflexionAgent (exercise 3: the custom agent plus lessons written after every episode)
  * the commands that run the experiments and look at the results. Run them from the BALROG folder with the
    environment active:

        python assignment/assignment.py sweep ex1                  runs every cell (game x agent x model x repeat) of the
                                                                   exercise-1 grid that is not finished yet
        python assignment/assignment.py sweep ex1 qwen2.5-7b       only the cells of one model (or several, with commas)
        python assignment/assignment.py sweep ex1 gemma-4-26b babyai   only the cells of this model on this game
        python assignment/assignment.py keep_running gemma-4-26b ex1:babyai ex2 ex3
                                                                   the sweeps of one model again and again, every 30 min
                                                                   (cloud models stop at their daily quota)
        python assignment/assignment.py collect ex1                writes assignment/results/ex1_matrix.csv (the finished cells)
        python assignment/assignment.py status ex1                 progress of every cell
        python assignment/assignment.py failures ex1               invalid-answer rate, stuck rate and top action per cell
        python assignment/assignment.py peek DIR                   one line per episode of a cell
        python assignment/assignment.py peek DIR goto 0            the steps of one episode (task name, episode number)
        python assignment/assignment.py compare DIR_A DIR_B        mean, standard error and z-test between two cells
                                                                   (several folders per side, separated by commas)
        python assignment/assignment.py per_task DIR[,DIR]         progression per task, first half vs second half
        python assignment/assignment.py baba_subset DIR            an exercise-1 Baba cell on the 20 puzzles of exercises 2 and 3
        python assignment/assignment.py lessons DIR [N]            the lessons a reflexion cell wrote (N examples per task)
        python assignment/assignment.py plot                       bar chart of ex1_matrix.csv next to a full-precision reference sweep

A cell is one (game, agent, model, repeat). Its results go to assignment/results/<exercise>/<game>__<agent>__<model>__r<repeat>/
and BALROG continues an unfinished cell where it stopped (for example at a daily API limit).
API keys are read from ../keys.env, outside the repository.
"""
import os
import sys
import csv
import io
import json
import math
import glob
import time
import subprocess

from balrog.agents.base import BaseAgent


######## Settings of the experiments

RESULTS_DIR = "assignment/results"
KEYS_FILE = "../keys.env"
OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434/v1")   # where Ollama runs (we ran it on the Windows host, BALROG in WSL)
HISTORY = 16                                  # observations in the prompt, the BALROG paper's setting

# name -> client, model id, base url, key variable, workers, extra eval.py settings
MODELS = {
    "qwen2.5-0.5b": ["vllm", "qwen2.5:0.5b", OLLAMA, "", 1, ""],
    "qwen2.5-1.5b": ["vllm", "qwen2.5:1.5b", OLLAMA, "", 1, ""],
    "qwen2.5-3b": ["vllm", "qwen2.5:3b", OLLAMA, "", 1, ""],
    "qwen2.5-7b": ["vllm", "qwen2.5:7b", OLLAMA, "", 1, ""],
    "llama3.1-8b": ["vllm", "llama3.1:8b", OLLAMA, "", 1, ""],
    "olmo2-7b": ["vllm", "olmo2:7b", OLLAMA, "", 1, ""],
    "deepseek-r1-8b": ["vllm", "deepseek-r1:8b", OLLAMA, "", 1, "client.generate_kwargs.max_tokens=4096"],   # thinks before every answer, 4k tokens at most
    "gemini-3.5-flash-lite": ["gemini", "gemini-3.5-flash-lite", "", "GEMINI_API_KEY", 1, "client.generate_kwargs.thinking_budget=minimal client.min_delay=4"],
    "gemma-4-26b": ["gemini", "gemma-4-26b-a4b-it", "", "GEMINI_API_KEY", 5, "client.min_delay=7 client.max_retries=15"],   # slow API (30-100 s per call, bursts of 500 errors), 16k tokens per minute: 5 episodes in flight
    # the two Groq models were stopped on 10 Oct (200,000 tokens a day could not finish their BabyAI cells); their partial results stay in results/ex1
    "gpt-oss-120b": ["compat", "openai/gpt-oss-120b", "https://api.groq.com/openai/v1", "GROQ_API_KEY", 1, "client.generate_kwargs.reasoning_effort=low client.min_delay=6"],
    "qwen3.8-27b": ["compat", "qwen/qwen3.8-27b", "https://api.groq.com/openai/v1", "GROQ_API_KEY", 1, "client.generate_kwargs.reasoning_effort=low client.min_delay=6"],
}

# name -> eval.py settings of the agent
AGENTS = {
    "naive": "agent.type=naive",
    "cot": "agent.type=cot",                                                                # BALROG's own chain-of-thought agent, for comparison
    "custom": "agent.type=custom",                                                          # all three harness fixes
    "custom-fix": "agent.type=custom agent.loop_feedback=False agent.break_loops=False",   # only the action parsing
    "custom-fix-warn": "agent.type=custom agent.break_loops=False",                        # parsing and the loop warning
    "reflexion": "agent.type=reflexion",                                                    # custom + lessons across episodes
}

# game -> episodes per task, extra eval.py settings (task subsets and step limits that keep the runs affordable)
GAMES = {
    "babyai": [10, ""],
    "babaisai": [1, ""],
    "babaisai-x2": [2, ""],      # exercise 3: two attempts per puzzle, the second one reads the lesson of the first
    "textworld": [5, ""],
    "crafter": [5, "envs.crafter_kwargs.max_episode_steps=300"],
    "minihack": [3, "tasks.minihack_tasks=[MiniHack-MazeWalk-9x9-v0,MiniHack-Corridor-R3-v0,MiniHack-CorridorBattle-Dark-v0,MiniHack-Quest-Easy-v0]"],
    "nle": [1, ""],
}
TASKS_PER_GAME = {"babyai": 5, "babaisai": 40, "textworld": 3, "crafter": 1, "minihack": 4, "nle": 1}
FEWER_EPISODES = {"deepseek-r1-8b": 2}      # models that are too slow for the full episode count (episodes per task)

# Exercises 2 and 3 use every second Baba Is AI puzzle (20 of the 40): a Baba episode costs about 100 long prompts.
BABA_SUBSET = ["env/make_win-distr_obj_rule", "env/goto_win", "env/goto_win-distr_rule", "env/make_win-distr_obj",
               "env/make_win", "env/two_room-goto_win", "env/two_room-goto_win-distr_rule",
               "env/two_room-goto_win-distr_obj-irrelevant_rule", "env/two_room-break_stop-goto_win-distr_obj_rule",
               "env/two_room-break_stop-goto_win-distr_rule", "env/two_room-break_stop-goto_win",
               "env/two_room-maybe_break_stop-goto_win", "env/two_room-maybe_break_stop-goto_win-distr_rule",
               "env/two_room-make_win-distr_obj_rule", "env/two_room-make_win", "env/two_room-make_win-distr_obj",
               "env/two_room-break_stop-make_win-distr_obj_rule", "env/two_room-break_stop-make_win",
               "env/two_room-break_stop-make_win-distr_obj", "env/two_room-make_you-make_win"]

# the cells of each exercise: game, agent, model, repeat
GRIDS = {"ex1": [], "ex2": [], "ex3": []}
for model in ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "llama3.1-8b", "olmo2-7b"]:
    for game in ["babyai", "babaisai", "textworld", "crafter", "minihack"]:
        GRIDS["ex1"].append([game, "naive", model, 1])
GRIDS["ex1"].append(["babyai", "naive", "deepseek-r1-8b", 1])
# cloud models: the games depend on the free daily quota (Gemma 4: 14,400 requests/day, Gemini Flash-Lite: 500 requests/day,
# Groq: 200,000 tokens/day, which is about 200 steps)
CLOUD_GAMES = {
    "gemma-4-26b": ["babyai", "babaisai", "textworld"],       # Crafter, MiniHack and NetHack dropped on 10 Oct: quota
    "gemini-3.5-flash-lite": ["babyai", "textworld"],
}
for model in CLOUD_GAMES:
    for game in CLOUD_GAMES[model]:
        GRIDS["ex1"].append([game, "naive", model, 1])
for model in ["qwen2.5-7b"]:                     # one NetHack episode, just to see what happens
    GRIDS["ex1"].append(["nle", "naive", model, 1])

EX23_MODELS = ["qwen2.5-1.5b", "qwen2.5-7b", "llama3.1-8b", "gemma-4-26b"]
for model in EX23_MODELS:
    GRIDS["ex2"].append(["babyai", "custom", model, 1])
    GRIDS["ex2"].append(["babyai", "custom-fix", model, 1])         # ablation
    GRIDS["ex2"].append(["babyai", "custom-fix-warn", model, 1])    # ablation
    GRIDS["ex2"].append(["babyai", "cot", model, 1])                # the lecture's first suggestion, as a reference
    for repeat in ([2] if model == "gemma-4-26b" else [2, 3]):     # repeated runs for the error bars (Gemma: two runs, quota)
        GRIDS["ex2"].append(["babyai", "naive", model, repeat])
        GRIDS["ex2"].append(["babyai", "custom", model, repeat])
    GRIDS["ex2"].append(["babaisai", "custom", model, 1])
    GRIDS["ex2"].append(["textworld", "custom", model, 1])
for agent in ["custom-fix", "custom"]:          # the 0.5B model, where 30% of the answers were not valid actions
    GRIDS["ex2"].append(["babyai", agent, "qwen2.5-0.5b", 1])
for model in EX23_MODELS:
    GRIDS["ex3"].append(["babyai", "reflexion", model, 1])
    GRIDS["ex3"].append(["babaisai-x2", "reflexion", model, 1])
    for repeat in ([] if model == "gemma-4-26b" else [2, 3]):      # Gemma: one run (quota)
        GRIDS["ex3"].append(["babyai", "reflexion", model, repeat])
    if model != "gemma-4-26b":    # one attempt per puzzle, so no lesson is ever read: a second run of the exercise-2 agent
        GRIDS["ex3"].append(["babaisai", "reflexion", model, 1])


######## The exercise-2 agent

class CustomAgent(BaseAgent):
    """The naive agent plus three generic harness fixes, each of which can be switched off in the config:

    fix_actions:   the answer of the LLM is searched for a valid action (case-insensitive), instead of requiring the
                   answer to be exactly one action. Without this, answers like "Go forward" or "toggle\\nforward" are
                   invalid and BALROG silently plays the default action of the game.
    loop_feedback: when the last actions repeat (the same action, or two actions alternating) while the observation
                   does not change, the LLM is told so and asked to choose a different action.
    break_loops:   if the LLM still chooses the looping action, the harness replaces it by another valid action.
    """

    def __init__(self, client_factory, prompt_builder, config):
        super().__init__(client_factory, prompt_builder)
        self.client = client_factory()
        self.fix_actions = config.agent.fix_actions
        self.loop_feedback = config.agent.loop_feedback
        self.break_loops = config.agent.break_loops
        self.valid_actions = None   # the actions of the game, given by the evaluator (None = free text, like TextWorld)
        self.observations = []      # the observation texts of this episode
        self.actions = []           # the actions chosen so far in this episode

    def start_episode(self, task, action_space):
        """Called by the evaluator before every episode."""
        try:
            self.valid_actions = list(action_space)
        except TypeError:
            self.valid_actions = None
        self.observations = []
        self.actions = []

    def end_episode(self, progression):
        """Called by the evaluator after every episode (used by the self-reflection agent)."""
        pass

    def act(self, obs, prev_action=None):
        if prev_action:
            self.prompt_builder.update_action(prev_action)
        self.prompt_builder.update_observation(obs)
        self.observations.append(obs["text"]["long_term_context"])

        messages = self.prompt_builder.get_prompt()

        looping_actions = self.detect_loop()
        if self.loop_feedback and len(looping_actions) > 0:
            warning = ("WARNING: you are going in circles. Your last actions were " + ", ".join(self.actions[-4:])
                       + " and the observation did not change. Do not choose " + " or ".join(looping_actions)
                       + " now, choose a different action.")
            messages[-1].content += "\n\n" + warning

        instruction = "You always have to output one of the above actions at a time and no other text. You always have to output an action until the episode terminates."
        messages[-1].content += "\n\n" + instruction

        response = self.client.generate(messages)
        action = self.parse_action(response.completion)

        note = ""   # what the harness did this step, saved in the "Reasoning" column of the step log
        if len(looping_actions) > 0 and self.loop_feedback:
            note = "loop warning (" + ", ".join(looping_actions) + ")"
        if self.break_loops and action in looping_actions and self.valid_actions is not None:
            others = [a for a in self.valid_actions if a not in looping_actions]
            replacement = others[len(self.actions) % len(others)]   # take turns over the other actions
            note = note + "; replaced " + action + " by " + replacement
            action = replacement

        self.actions.append(action)
        if response.reasoning:   # keep the model's own thinking (Gemini models) behind the note
            note = (note + "\n" + response.reasoning).strip()
        return response._replace(completion=action, reasoning=note)

    def parse_action(self, answer):
        """Returns the first valid action that occurs in the answer, or the cleaned answer if there is none."""
        answer = answer.strip()
        if not self.fix_actions or self.valid_actions is None:
            return answer
        best = None
        best_position = len(answer)
        for action in self.valid_actions:
            position = answer.lower().find(action.lower())
            if position != -1 and (position < best_position or (position == best_position and len(action) > len(best))):
                best = action
                best_position = position
        if best is None:
            return answer
        return best

    def detect_loop(self):
        """Returns the actions of a loop: the same (observation, action) pair repeated three times in a row (twice at the
        start of an episode), or two pairs alternating over the last four to six steps. Empty if there is no loop."""
        for period in [1, 2]:
            steps = 2 * period
            if len(self.actions) < steps or len(self.observations) < steps + 1:
                continue
            repeating = True
            for i in range(1, steps + 1):
                same_observation = self.observations[-i] == self.observations[-i - period] if i + period <= len(self.observations) else True
                same_action = self.actions[-i] == self.actions[-i - period] if i + period <= len(self.actions) else True
                if not same_observation or not same_action:
                    repeating = False
            if repeating:
                return sorted(set(self.actions[-period:]))
        return []


######## The exercise-3 agent

class ReflexionAgent(CustomAgent):
    """Self-reflection across episodes, in the style of Reflexion (Shinn et al., 2024).

    After every episode the LLM is shown the outcome and the last steps of the episode and writes a short lesson.
    The lessons of earlier episodes of the same task are added to the instruction prompt of the next episodes.
    The agent itself is the CustomAgent of exercise 2, so the only difference is the reflection.
    """

    def __init__(self, client_factory, prompt_builder, config):
        super().__init__(client_factory, prompt_builder, config)
        self.max_lessons = config.agent.max_lessons       # how many lessons of a task are shown (the newest ones)
        self.reflect_steps = config.agent.reflect_steps   # how many of the last steps the LLM sees when reflecting
        self.lessons = {}                                 # task -> list of lessons
        self.task = None
        self.lessons_file = os.path.join(config.eval.resume_from, "lessons.jsonl") if config.eval.resume_from else None

    def start_episode(self, task, action_space):
        super().start_episode(task, action_space)
        self.task = task
        if self.lessons_file and os.path.exists(self.lessons_file):
            # the lessons of this task are read back from the file, so that they survive a restart of the run and are
            # shared between parallel workers (every worker has its own agent object)
            self.lessons[task] = []
            for line in open(self.lessons_file, encoding="utf-8"):
                record = json.loads(line)
                if record["task"] == task:
                    self.lessons[task].append(record["lesson"])

    def act(self, obs, prev_action=None):
        lessons = self.lessons.get(self.task, [])[-self.max_lessons:]
        if len(lessons) > 0 and len(self.observations) == 0:
            # first step of the episode: add the lessons to the instruction prompt (which the evaluator just set)
            text = "\n\nLessons you wrote down after your previous attempts at this task:\n"
            for i in range(len(lessons)):
                text += str(i + 1) + ". " + lessons[i] + "\n"
            self.prompt_builder.system_prompt += text
        return super().act(obs, prev_action)

    def end_episode(self, progression):
        """Asks the LLM to reflect on the episode that just ended and stores the lesson."""
        if progression >= 1.0:
            outcome = "You solved the task."
        elif progression > 0:
            outcome = "You solved " + format(100 * progression, ".0f") + "% of the task."
        else:
            outcome = "You did not solve the task."
        steps = ""
        first = max(0, len(self.actions) - self.reflect_steps)
        for i in range(first, len(self.actions)):
            steps += "Observation:\n" + self.observations[i] + "\nYour action: " + self.actions[i] + "\n\n"
        prompt = (self.prompt_builder.system_prompt
                  + "\n\nThe episode is over after " + str(len(self.actions)) + " steps. " + outcome
                  + "\nThese were your last steps:\n\n" + steps
                  + "Reflect on this attempt in two or three sentences: what went wrong or right, and what you should do "
                  + "differently in your next attempt at this task. Be concrete about the actions. Output only the lesson.")
        messages = self.prompt_builder.get_prompt()[:1]   # one message with the instruction prompt
        messages[0].content = prompt
        response = self.client.generate(messages)
        lesson = response.completion.strip().replace("\n", " ")
        self.lessons.setdefault(self.task, []).append(lesson)
        if self.lessons_file:
            with open(self.lessons_file, "a", encoding="utf-8") as f:
                f.write(json.dumps({"task": self.task, "progression": progression, "steps": len(self.actions), "lesson": lesson}) + "\n")


######## Running the cells of an exercise

def env_name(game):
    return game.replace("-x2", "")    # the BALROG name of the game ("babaisai-x2" is Baba Is AI with two attempts per puzzle)


def cell_dir(exercise, game, agent, model, repeat):
    if agent == "naive" and repeat == 1:
        exercise = "ex1"          # the first naive run of every model is part of exercise 1
    return RESULTS_DIR + "/" + exercise + "/" + game + "__" + agent + "__" + model + "__r" + str(repeat)


def run_cell(exercise, game, agent, model, repeat):
    client, model_id, base_url, key_name, workers, model_settings = MODELS[model]
    episodes, game_settings = GAMES[game]
    episodes = FEWER_EPISODES.get(model, episodes)
    if env_name(game) == "babaisai" and (exercise != "ex1" or model == "gemma-4-26b"):   # Gemma: subset in ex1 too (quota)
        game_settings = "tasks.babaisai_tasks=[" + ",".join(BABA_SUBSET) + "]"
    if env_name(game) == "babaisai" and model == "gemma-4-26b":
        workers = 3                               # Baba prompts are 4-5k tokens: 5 workers only produce 429s at 16k tokens/min
    run_dir = cell_dir(exercise, game, agent, model, repeat)
    os.makedirs(run_dir, exist_ok=True)

    keys = {}
    if os.path.exists(KEYS_FILE):
        for line in open(KEYS_FILE):
            if "=" in line:
                name, value = line.strip().split("=", 1)
                keys[name] = value
    env = dict(os.environ)
    if key_name != "":
        env[key_name] = keys[key_name]
        env["COMPAT_API_KEY"] = keys[key_name]

    command = [sys.executable, "eval.py",
               "agent.max_text_history=" + str(HISTORY),
               "agent.max_image_history=0",
               "envs.names=" + env_name(game),
               "eval.num_episodes." + env_name(game) + "=" + str(episodes),
               "eval.num_workers=" + str(workers),
               "eval.resume_from=" + run_dir,       # a fixed folder name, so that an interrupted cell can continue
               "client.client_name=" + client,
               "client.model_id=" + model_id,
               "client.base_url=" + base_url,
               "client.timeout=600",
               "client.max_retries=5"]           # about one minute of retries, then the episode is given up and retried by keep_running
    command = command + AGENTS[agent].split() + model_settings.split() + game_settings.split()
    print("\n=== " + run_dir)
    subprocess.run(command, env=env)


def finished(exercise, game, agent, model, repeat):
    summary_file = cell_dir(exercise, game, agent, model, repeat) + "/summary.json"
    if not os.path.exists(summary_file):
        return False
    summary = json.load(open(summary_file))
    if env_name(game) not in summary["environments"]:      # every episode failed (for example at a daily API quota)
        return False
    tasks = TASKS_PER_GAME[env_name(game)]
    if env_name(game) == "babaisai" and (exercise != "ex1" or model == "gemma-4-26b"):
        tasks = len(BABA_SUBSET)
    expected = tasks * FEWER_EPISODES.get(model, GAMES[game][0])
    return summary["environments"][env_name(game)]["episodes_played"] >= expected


def sweep(exercise, only_models=None, only_game=None):
    """Runs every cell of the exercise that is not finished yet, then collects the matrix."""
    for game, agent, model, repeat in GRIDS[exercise]:
        if only_models is not None and model not in only_models:
            continue
        if only_game is not None and game != only_game:
            continue
        if not finished(exercise, game, agent, model, repeat):
            run_cell(exercise, game, agent, model, repeat)
    collect(exercise)


def collect(exercise):
    """Collects the results of the finished cells into assignment/results/<exercise>_matrix.csv."""
    rows = []
    for game, agent, model, repeat in GRIDS[exercise]:
        summary_file = cell_dir(exercise, game, agent, model, repeat) + "/summary.json"
        if not os.path.exists(summary_file):
            continue
        summary = json.load(open(summary_file))
        if env_name(game) not in summary["environments"]:
            continue
        result = summary["environments"][env_name(game)]
        rows.append([game, agent, model, repeat, format(result["progression_percentage"], ".1f"), format(result["standard_error"], ".1f"),
                     result["episodes_played"], summary["total_input_tokens"], summary["total_output_tokens"], finished(exercise, game, agent, model, repeat)])
    with open(RESULTS_DIR + "/" + exercise + "_matrix.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["game", "agent", "model", "repeat", "progression", "standard_error", "episodes", "input_tokens", "output_tokens", "finished"])
        writer.writerows(rows)
    for row in rows:
        print(row)


def keep_running(model, items):
    """Runs the sweeps of one model again and again (every 30 minutes), so that cells that stopped at a daily API quota
    continue the next day. The exercises run in the given order; an exercise can be limited to one game with a colon
    (ex1:babyai)."""
    while True:
        for item in items:
            exercise, game = (item.split(":", 1) + [None])[:2]
            sweep(exercise, [model], game)
        time.sleep(1800)


######## Looking at the results

def episode_files(folder):
    """The per-episode json files of a results folder (one per episode)."""
    files = []
    for root, dirs, names in os.walk(folder):
        for name in names:
            if name.endswith(".json") and "_run_" in name:
                files.append(os.path.join(root, name))
    return files


def status(exercise):
    """How far the runs of one exercise are: finished episodes per cell and the mean progression so far."""
    folder = RESULTS_DIR + "/" + exercise
    for cell in sorted(os.listdir(folder)):
        if not os.path.isdir(folder + "/" + cell):
            continue
        progressions = []
        steps = 0
        for path in episode_files(folder + "/" + cell):
            episode = json.load(open(path))
            progressions.append(episode["progression"])
            steps = steps + episode["num_steps"]
        done = "summary" if os.path.exists(folder + "/" + cell + "/summary.json") else "running"
        errors = 0
        if os.path.exists(folder + "/" + cell + "/eval.log"):
            for line in open(folder + "/" + cell + "/eval.log", encoding="utf-8", errors="replace"):
                if " - ERROR - " in line:
                    errors = errors + 1
        mean = 100 * sum(progressions) / len(progressions) if len(progressions) > 0 else 0.0
        print(cell.ljust(48), done.ljust(8), "episodes", str(len(progressions)).rjust(3), " steps", str(steps).rjust(6),
              " progression so far", (format(mean, ".1f") + "%").rjust(7), " api errors", errors)


def failures(exercise):
    """Failure statistics of every cell: how long the episodes were, how often the answer was not a valid action,
    how often the agent was stuck (same action and same observation as in the step before) and the most chosen action."""
    folder = RESULTS_DIR + "/" + exercise
    csv.field_size_limit(10_000_000)
    print("cell".ljust(48), "episodes", "steps/ep", "solved", "invalid", "stuck", "top action")
    for cell in sorted(os.listdir(folder)):
        if not os.path.isdir(folder + "/" + cell):
            continue
        episodes = steps = invalid = stuck = 0
        solved = 0.0
        actions = {}
        for path in episode_files(folder + "/" + cell):
            episode = json.load(open(path))
            episodes = episodes + 1
            steps = steps + episode["num_steps"]
            solved = solved + episode["progression"]
            invalid = invalid + len(episode["failed_candidates"])
            for action in episode["action_frequency"]:
                actions[action] = actions.get(action, 0) + episode["action_frequency"][action]
            # the csv with the steps of this episode
            text = open(path.replace(".json", ".csv"), encoding="utf-8", errors="replace").read().replace("\0", "")
            rows = list(csv.reader(io.StringIO(text)))[1:]
            for i in range(1, len(rows)):
                if rows[i][1] == rows[i - 1][1] and rows[i][3] == rows[i - 1][3]:
                    stuck = stuck + 1
        if episodes == 0:
            continue
        top = max(actions, key=actions.get)
        print(cell.ljust(48), str(episodes).rjust(8), format(steps / episodes, ".0f").rjust(8), format(100 * solved / episodes, ".0f").rjust(5) + "%",
              format(100 * invalid / steps, ".0f").rjust(6) + "%", format(100 * stuck / steps, ".0f").rjust(5) + "%",
              " " + top + " " + format(100 * actions[top] / steps, ".0f") + "%")


def peek(folder, task=None, number=None):
    """One line per episode of a cell, or the steps of one episode (task name and episode number)."""
    if task is None:
        for path in sorted(episode_files(folder)):
            episode = json.load(open(path))
            actions = episode["action_frequency"]
            most_common = max(actions, key=actions.get)
            print(os.path.basename(path).ljust(40), "steps", str(episode["num_steps"]).rjust(4), " progression", format(episode["progression"], ".2f"),
                  " invalid outputs", str(len(episode["failed_candidates"])).rjust(3), " most common action:", most_common, actions[most_common],
                  " tokens in/out", episode["input_tokens"], episode["output_tokens"])
    else:
        csv.field_size_limit(10_000_000)
        for root, dirs, names in os.walk(folder):
            for name in names:
                if name == task + "_run_" + number.zfill(2) + ".csv":
                    for row in csv.reader(open(os.path.join(root, name), encoding="utf-8")):
                        step, action, reasoning, observation, reward, done = row
                        print("--- step", step, "| action:", action, "| reward:", reward, "| done:", done)
                        if reasoning:
                            print("reasoning:", reasoning[:600])
                        print(observation[:700])


def progressions(folders):
    """The progression of every episode in the folders (separated by commas)."""
    values = []
    for folder in folders.split(","):
        for path in episode_files(folder):
            values.append(json.load(open(path))["progression"])
    return values


def compare(folders_a, folders_b):
    """Mean, standard error and a two-sample z-test between two cells, episode by episode."""
    a = progressions(folders_a)
    b = progressions(folders_b)
    mean_a = sum(a) / len(a)
    mean_b = sum(b) / len(b)
    var_a = sum((x - mean_a) ** 2 for x in a) / len(a)     # population variance, the same definition as BALROG's standard_error
    var_b = sum((x - mean_b) ** 2 for x in b) / len(b)
    se_a = math.sqrt(var_a / len(a))
    se_b = math.sqrt(var_b / len(b))
    # two-sample z-test on the difference of the means (the episodes are independent)
    spread = math.sqrt(se_a ** 2 + se_b ** 2)
    z = (mean_b - mean_a) / spread if spread > 0 else 0.0            # both sides constant: nothing to test
    p = math.erfc(abs(z) / math.sqrt(2)) if spread > 0 else 1.0     # two-sided p-value
    print("A:", len(a), "episodes, progression", format(100 * mean_a, ".1f"), "% +-", format(100 * se_a, ".1f"))
    print("B:", len(b), "episodes, progression", format(100 * mean_b, ".1f"), "% +-", format(100 * se_b, ".1f"))
    print("difference B - A:", format(100 * (mean_b - mean_a), ".1f"), "points, z =", format(z, ".2f"), ", p =", format(p, ".3f"))


def per_task(folders):
    """Progression per task (several folders, separated by commas, are pooled), and the first half versus the second
    half of the episodes of every task. The reflexion agent plays the episodes of a task one after the other and reads
    the lessons of the earlier ones, so if the lessons help, the second half should go better than the first (on Baba
    Is AI with two attempts per puzzle: the second attempt better than the first)."""
    totals = {}
    first = []
    second = []
    for folder in folders.split(","):
        runs = {}
        for path in sorted(glob.glob(folder + "/**/*_run_*.json", recursive=True)):   # sorted = in the order they were played
            record = json.load(open(path, encoding="utf-8"))
            task = record["task"].split("/")[-1]
            runs.setdefault(task, []).append(record["progression"])
        for task in runs:
            half = len(runs[task]) // 2
            first += runs[task][:half]
            second += runs[task][half:]
            totals.setdefault(task, []).extend(runs[task])
    for task in sorted(totals):
        values = totals[task]
        print(format(task, "50") + format(100 * sum(values) / len(values), "6.1f") + " %  (" + str(len(values)) + " episodes)")
    print("first half of the episodes of every task: " + format(100 * sum(first) / len(first), ".1f") + " %, second half: "
          + format(100 * sum(second) / len(second), ".1f") + " %")


def baba_subset(folder):
    """Progression of an exercise-1 Baba Is AI cell on the 20 puzzles that exercises 2 and 3 use (the naive baseline
    for the same puzzles)."""
    values = []
    for path in episode_files(folder):
        episode = json.load(open(path))
        if episode["task"] in BABA_SUBSET:
            values.append(episode["progression"])
    mean = sum(values) / len(values)
    error = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values) / len(values))   # like BALROG's standard_error
    print(len(values), "episodes on the subset: progression", format(100 * mean, ".1f"), "% +-", format(100 * error, ".1f"))


def lessons(folder, examples=1):
    """The lessons that the reflexion agent wrote (lessons.jsonl): how many per task, how long, the progression of the
    episodes they were written after, and a few examples."""
    by_task = {}
    for line in open(folder + "/lessons.jsonl", encoding="utf-8"):
        record = json.loads(line)
        task = record["task"].split("/")[-1]
        by_task.setdefault(task, []).append(record)
    for task in by_task:
        records = by_task[task]
        words = sum(len(r["lesson"].split()) for r in records) / len(records)
        solved = sum(1 for r in records if r["progression"] >= 1.0)
        print("=== " + task + ": " + str(len(records)) + " lessons, " + format(words, ".0f") + " words on average, written after "
              + str(solved) + " solved and " + str(len(records) - solved) + " failed episodes")
        for r in records[:examples]:
            print("   [" + ("solved" if r["progression"] >= 1.0 else "failed") + ", " + str(r["steps"]) + " steps] " + r["lesson"][:400])


def plot():
    """The progression per game for the naive agent (exercise 1): our runs as bars with standard errors and the course
    sweep as grey crosses, from assignment/results/ex1_matrix.csv."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    games = ["babyai", "babaisai", "textworld", "crafter", "minihack"]
    titles = ["BabyAI", "Baba Is AI", "TextWorld", "Crafter", "MiniHack"]
    models = ["qwen2.5-0.5b", "qwen2.5-1.5b", "qwen2.5-3b", "qwen2.5-7b", "llama3.1-8b", "olmo2-7b", "deepseek-r1-8b",
              "gemma-4-26b", "gemini-3.5-flash-lite"]
    labels = ["Qwen 0.5B", "Qwen 1.5B", "Qwen 3B", "Qwen 7B", "Llama 8B", "OLMo 7B", "DeepSeek 8B", "Gemma 26B", "Flash-Lite"]
    # the course sweep (naive agent, Qwen2.5-Instruct in full precision), copied from BALROG_sweep_final.log
    course = {
        "qwen2.5-0.5b": {"babyai": 0.0, "babaisai": 2.52, "textworld": 0.20, "crafter": 8.18, "minihack": 0.0},
        "qwen2.5-1.5b": {"babyai": 42.0, "babaisai": 7.50, "textworld": 0.78, "crafter": 12.73, "minihack": 2.5},
        "qwen2.5-3b": {"babyai": 12.0, "babaisai": 3.33, "textworld": 3.73, "crafter": 20.0, "minihack": 5.0},
        "qwen2.5-7b": {"babyai": 32.0, "babaisai": 10.0, "textworld": 3.53, "crafter": 15.45, "minihack": 0.0},
    }
    results = {}   # (game, model) -> [progression, standard error]
    for row in csv.DictReader(open(RESULTS_DIR + "/ex1_matrix.csv")):
        if row["agent"] == "naive" and row["repeat"] == "1" and row["finished"] == "True":
            results[(row["game"], row["model"])] = [float(row["progression"]), float(row["standard_error"])]
    fig, axes = plt.subplots(1, len(games), figsize=(13, 3.0), sharey=True)
    for i in range(len(games)):
        ax = axes[i]
        for j in range(len(models)):
            if (games[i], models[j]) in results:
                value, error = results[(games[i], models[j])]
                ax.bar(j, value, yerr=error, color="tab:blue" if j < 7 else "tab:orange", capsize=2)
            if models[j] in course:
                ax.plot(j, course[models[j]][games[i]], "x", color="gray")
        ax.set_title(titles[i])
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels(labels, rotation=90, fontsize=7)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("progression (%)")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR + "/ex1_progression.pdf")
    print("saved " + RESULTS_DIR + "/ex1_progression.pdf")


######## Command line

USAGE = "usage: python assignment/assignment.py sweep|collect|keep_running|status|failures|peek|compare|per_task|baba_subset|lessons|plot ... (see the top of the file)"

if __name__ == "__main__":
    args = sys.argv[1:]
    command = args[0] if args else ""
    if command == "sweep" and len(args) >= 2 and args[1] in GRIDS:
        sweep(args[1], args[2].split(",") if len(args) > 2 else None, args[3] if len(args) > 3 else None)
    elif command == "collect" and len(args) == 2 and args[1] in GRIDS:
        collect(args[1])
    elif command == "keep_running" and len(args) >= 3:
        keep_running(args[1], args[2:])
    elif command == "status" and len(args) == 2:
        status(args[1])
    elif command == "failures" and len(args) == 2:
        failures(args[1])
    elif command == "peek" and len(args) in (2, 4):
        peek(args[1], args[2] if len(args) == 4 else None, args[3] if len(args) == 4 else None)
    elif command == "compare" and len(args) == 3:
        compare(args[1], args[2])
    elif command == "per_task" and len(args) == 2:
        per_task(args[1])
    elif command == "baba_subset" and len(args) == 2:
        baba_subset(args[1])
    elif command == "lessons" and len(args) in (2, 3):
        lessons(args[1], int(args[2]) if len(args) == 3 else 1)
    elif command == "plot" and len(args) == 1:
        plot()
    else:
        print(USAGE)
