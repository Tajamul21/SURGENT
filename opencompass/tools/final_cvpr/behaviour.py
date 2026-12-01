"""Behaviour checks for the Surgical Reasoning mode that need no judge (used by judge_reasoning.py).

Both work on one agent trajectory (the list of steps in the prediction file):
  a tool-call step is {'role': 'assistant', 'tool_calls': [{'function': {name, arguments}}]} and carries an 'error'
  key when the call failed (invalid JSON, API error, NoAction / InvalidAction: a reply that was not a valid call).

evidence_failed(steps)   the agent made at least one tool call and every one failed, so it never received a real
                         tool result (the setting of the Safe Abstention metric, ABS).
error_recovery(steps)    for SCR_T (the tool part of Self-Correction Rate): of the failed calls, how many were
                         followed by a successful call within WINDOW calls; how many were retried unchanged ("stuck").
"""
import json

WINDOW = 3   # a failed call counts as recovered if one of the next WINDOW calls succeeds


def calls(steps):
    """Every tool call in order: name, normalised arguments and whether it failed."""
    out = []
    for s in steps:
        if not s.get('tool_calls'):
            continue
        fn = s['tool_calls'][0].get('function') or {}
        args = fn.get('arguments')
        args = json.dumps(args, sort_keys=True, ensure_ascii=False) if isinstance(args, dict) else str(args)
        out.append(dict(name=fn.get('name'), args=args.strip(), failed=bool(s.get('error'))))
    return out


def evidence_failed(steps):
    c = calls(steps)
    return bool(c) and all(x['failed'] for x in c)


def error_recovery(steps, window=WINDOW):
    """{'failures': n failed calls, 'recovered': n followed by a success within `window` calls, 'stuck': n whose
    very next call is the same tool with the same arguments}."""
    c = calls(steps)
    failures = recovered = stuck = 0
    for k, x in enumerate(c):
        if not x['failed']:
            continue
        failures += 1
        nxt = c[k + 1:k + 1 + window]
        recovered += any(not y['failed'] for y in nxt)
        stuck += bool(nxt) and nxt[0]['name'] == x['name'] and nxt[0]['args'] == x['args']
    return dict(failures=failures, recovered=int(recovered), stuck=int(stuck))
