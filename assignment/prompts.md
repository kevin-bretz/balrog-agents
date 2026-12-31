# The prompts, and why they look like they do

Every step, BALROG sends the LLM one conversation: the game's instruction prompt, then the last 16 observations
(as user turns) and the agent's last actions (as assistant turns), and finally the agent's instruction appended to
the newest observation. The texts below are copied from the code; nothing else is sent.

## 1. Game instruction prompt (BALROG, unchanged)

Example for BabyAI (`balrog/environments/babyai_text/__init__.py`), the mission is filled in per episode:

```
You are an agent playing a simple navigation game. Your goal is to {mission}. The following are the possible actions you can take in the game, followed by a short description of each action:

turn left: turn to the left,
turn right: turn to the right,
go forward: take one step forward,
pick up: pick up the object below you,
drop: drop the object that you are holding,
toggle: manipulate the object in front of you.

In a moment I will present you an observation.

Tips:
- Once the desired object you want to interact or pickup in front of you, you can use the 'toggle' action to interact with it.
- It doesn't make sense to repeat the same action over and over if the observation doesn't change.

PLAY!
```

The other games have the same structure (rules, the list of valid actions with one line of description each, tips).
We did not change these prompts, so that our numbers stay comparable with the BALROG paper and the course sweep.

## 2. Naive agent (BALROG, unchanged, exercise 1)

Appended to the newest observation:

```
You always have to output one of the above actions at a time and no other text. You always have to output an action until the episode terminates.
```

Why: the answer is used as the action verbatim. BALROG only keeps letters, spaces and colons from the answer and
then requires an exact match with one of the valid actions; anything else becomes the game's default action
(`go forward` in BabyAI, `idle` in Baba Is AI, `Noop` in Crafter) and the next observation starts with
"Your previous output did not contain a valid action. Defaulted to action: ...".

## 3. Chain-of-thought agent (BALROG, unchanged, reference in exercise 2)

```
First think about what's the best course of action step by step.
Finally, provide a single output action at the end of the message in the form of: ACTION: <action>
```

Why: the lecture's first suggested extension. The text after `ACTION:` is the action; the thoughts are kept in the
history as "Previous plan:" for the next step (`agent.remember_cot=True`).

## 4. Our custom agent (exercise 2, `assignment/assignment.py`)

The same naive instruction as in 2, plus, only when the agent detects a loop (the same action, or two alternating
actions, repeated while the observation did not change), this warning in front of it:

```
WARNING: you are going in circles. Your last actions were {last four actions} and the observation did not change. Do not choose {looping action(s)} now, choose a different action.
```

Why: the trajectories of exercise 1 showed that the models repeat one action for dozens of steps (Qwen2.5-7B chose
"pick up" 47% of the time on BabyAI, gpt-oss-120b alternated turn left / turn right for 64 steps). The warning is
the prompt part of the fix; the other two parts are in the harness (the answer is searched for a valid action
instead of requiring an exact match, and an action that keeps looping is replaced by another valid action).

## 5. Our reflexion agent (exercise 3, `assignment/assignment.py`)

After an episode, the LLM gets the game's instruction prompt followed by:

```
The episode is over after {n} steps. You solved the task. / You did not solve the task. / You solved {p}% of the task.
These were your last steps:

Observation:
{observation}
Your action: {action}

... (the last 12 steps)

Reflect on this attempt in two or three sentences: what went wrong or right, and what you should do differently in your next attempt at this task. Be concrete about the actions. Output only the lesson.
```

The answer (the lesson) is stored per task. In the next episodes of the same task, the instruction prompt gets this
appended before the first step:

```
Lessons you wrote down after your previous attempts at this task:
1. {lesson}
2. {lesson}
...
```

(the newest five lessons). Why: this is Reflexion's loop in BALROG terms: the trajectory is the short-term memory,
the game's progression is the evaluator, the lesson is the self-reflection, and the list of lessons is the
long-term memory that the actor reads. Only the lesson prompt and the lesson list are added; the agent that acts is
the custom agent of exercise 2, so the comparison custom vs reflexion isolates the effect of the reflection.
