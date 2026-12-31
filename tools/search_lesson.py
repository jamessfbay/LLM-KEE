"""JSON adapter for the native offline learner. No Python learning fallback."""
from hashlib import sha256
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BINARY = ROOT / "target/release/kee-search"
SOURCES = (ROOT / "src/bin/kee-search.rs", ROOT / "Cargo.toml", ROOT / "Cargo.lock")
BUDGET = 6


def _run(op, **data):
    if not BINARY.is_file():
        raise RuntimeError("Build LLM-KEE with cargo build --release --locked --bin kee-search")
    expected = sha256(b"".join(path.read_bytes() for path in SOURCES)).hexdigest()
    actual = subprocess.check_output([BINARY, "--source-id"], text=True, env={}, timeout=10)
    if actual.strip() != expected:
        raise RuntimeError("Stale kee-search binary. Rebuild the locked release target.")
    result = subprocess.run([BINARY], input=json.dumps(dict(op=op, **data), allow_nan=False),
                            capture_output=True, text=True, timeout=120, env={})
    if result.returncode:
        raise ValueError(result.stderr.strip() or "native learner failed")
    return json.loads(result.stdout)


def _rules(items):
    return [(tuple(fields), horizon, weight) for fields, horizon, weight in items]


def predict(training, queries, rule):
    return _run("predict", history=training, queries=queries, rule=rule)


def revise(program, failures):
    return _rules(_run("revise", program=program, failures=failures))


def propose(history, parent=None, failures=()):
    lesson = _run("propose", history=history, parent=parent, failures=failures)
    lesson["parent"] = parent if parent is not None else _rules(lesson["parent"])
    lesson["candidate"] = _rules(lesson["candidate"])
    lesson["folds"] = list(map(tuple, lesson["folds"]))
    return lesson


def batch_search(history, queries, programs):
    results = _run("search", history=history, queries=queries, programs=programs)
    for result, program in zip(results, programs, strict=True):
        # Preserve the caller's list/tuple representation of the winning rule.
        winner, = _rules([result["rule"]])
        result["rule"] = program[_rules(program).index(winner)]
    return results


def search(history, queries, program):
    return batch_search(history, queries, [program])[0]


def optimize(history, parent, rejected, *, cached=True):
    result = _run("optimize", history=history, parent=parent, rejected=sorted(rejected), cached=cached)
    result["schedule"] = tuple(result["schedule"])
    return result
