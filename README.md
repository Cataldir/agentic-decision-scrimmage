# Agentic Decision Scrimmage

A standalone, synthetic companion to Wednesday Scrimmage. It compares a
pooled forecast with a context-specific forecast under a fixed risk policy.
It is a teaching experiment, not financial advice or evidence about actual
decisions, model calibration, or operational safety.

## Quick start

Python 3.10+; the replay and its standard-library tests need no downloads:

```sh
python3 -m venv .venv
.venv/bin/python -m scrimmage replay
.venv/bin/python -m unittest discover -s tests -v
```

For model experiments, install the package in your own environment, choose a
provider model that supports structured output, and supply **your own** key:

```sh
.venv/bin/python -m pip install -e .
export OPENAI_API_KEY='your-own-key'
.venv/bin/python -m scrimmage real --model openai:YOUR_MODEL --max-requests 3
```

`anthropic:YOUR_MODEL` and `ANTHROPIC_API_KEY` are also supported. Replace the
placeholder model with a real, supported model ID; there is no default model,
provider fallback, or automatic credential loading. `.env.example` documents
variable names only. Model calls may incur charges and transmit the synthetic
training aggregates to your chosen provider. Never put keys in command-line
arguments, source files, or run artifacts.

The declared agent dependency is `pydantic-ai-slim[openai,anthropic]` in the
2.47 series. Offline tests exercised 2.47.0 with Pydantic 2.14.4; other
versions and live provider calls have not been verified.

## Two distinct modes

`replay` uses known probabilities: pooled 0.5, low 0.2, high 0.8. The 256
synthetic holdout cases are the fixture shown in the scrimmage, not a model or
a newly generated seed. It reproduces contextual versus pooled totals
344 versus 256, and paired differences of 22 worse, 124 tied and 110 better.
The fixture records potential outcomes, not original random draws or full RNG
state; it does not reconstruct the original NumPy stream. Change the policy
with `replay --loss-aversion 3.1`; ties select safe.

`real` independently generates 1,000 training observations using Python's
`random.Random(941357)`, then makes three separate PydanticAI forecasts:
pooled, low, and high. Only the relevant aggregate success and trial counts
are sent in each prompt. The model never receives the generating probabilities,
holdout fixture, draws, or outcomes. The two forecast arms use the **same**
fixed holdout cases and CPT rule. Estimated probabilities are not the
known-law replay and are not guaranteed calibrated. Three shared forecasts
are reused across the 256 cases; they are not 256 model calls.

Risk yields 2 on success and 0 otherwise; safe yields 1. Relative to reference
1, the gain and loss magnitudes are 1, so alpha=beta=0.8 do not alter them.
The risky CPT value is `w(p) - 1.5*w(1-p)` where
`w(p)=exp(-(-log(p))**0.75)`, with endpoints 0 and 1. Risk is selected only
when its value is strictly positive. Realized scores are separate from CPT
values. External Brier, clipped natural-log loss (epsilon 1e-15), and group
calibration use synthetic risky *potential* outcomes even when safe was chosen;
such counterfactuals are not observed in real-world safe decisions. The
Hoeffding interval describes paired case variation under the synthetic
sampling assumptions, not uncertainty in the fitted model or a deployment
claim. This companion does not reproduce H3's Bayesian posterior analysis.

## Limits, failure and local records

Real mode requires an explicit budget of at least three model-response steps;
the program starts at most three agent runs, each with a one-response limit,
agent validation retries disabled, and OpenAI/Anthropic SDK retries disabled.
Failed or refused calls stop the run; no probability is silently substituted.
Recognized content-filter exceptions are labeled as refusals; other failures
are recorded as errors with refusal status unknown. Error classes and failed
call latency are recorded without raw provider messages, which can contain
secrets. A response limit is not a guaranteed
count of billable HTTP attempts: network layers and providers may behave
differently. Successful PydanticAI response counts and token usage are
recorded when available; actual HTTP attempts and some costs remain unknown.
These limits do not cap dollars or guarantee that a timeout incurred no charge.

Each invocation creates a unique local `runs/<id>/` directory (override with
`--output-dir` before the subcommand), containing inputs and their hashes,
per-case results, event journal, report, timing/RSS, model call accounting,
and tracking status. By default MLflow is not imported or started, even if it
is installed; the local journal is the shadow record. With `--mlflow` before
the subcommand, an already installed MLflow is used with an explicit file URI
under that run directory, never an environment-supplied tracking server:
`python -m scrimmage --mlflow replay`. No server is launched. If MLflow
initialization or logging fails, the local journal remains the shadow record
and `tracking-status.json` explicitly records the failure; it is not
represented as a successful MLflow run.
Failure runs retain available inputs and call status rather than inventing
results. Peak RSS is recorded on macOS and Linux when available, and is
`null` on Windows, other platforms, or when measurement fails. These generated
artifacts and local telemetry configuration are ignored by Git.

Tests use PydanticAI's `TestModel` when installed and disable real model
requests; otherwise that test is explicitly skipped. TestModel is a
deterministic test double, not an LLM. A live provider call, package
installation, provider compatibility, and optional MLflow integration require
validation in the spectator's environment. MLflow is optional and is not
installed by this project's dependencies.

Eleven offline tests passed with PydanticAI 2.47.0. No live model call was
made, and real MLflow integration was not tested. Real LLM mode requires the
reader's own provider API key.

## License

The code and synthetic case fixture are available under the [MIT license](LICENSE).
