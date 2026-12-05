import argparse
import ast
from pathlib import Path
import random
import re
from typing import Any, List, Optional, Sequence, Tuple


def functions(repo):
    path = repo / "data_juicer/ops/mapper/agent_dialog_normalize_mapper.py"
    module = ast.parse(path.read_text(encoding="utf-8"))
    definitions = ast.Module(body=[node for node in module.body if isinstance(node, ast.FunctionDef)], type_ignores=[])
    namespace = {"re": re, "Any": Any, "List": List, "Optional": Optional, "Sequence": Sequence, "Tuple": Tuple,
                 "DEFAULT_USER_LABEL": "User", "DEFAULT_ASSISTANT_LABEL": "Assistant"}
    exec(compile(definitions, str(path), "exec"), namespace)
    return namespace["_messages_to_history"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    baseline = functions(args.baseline)
    candidate = functions(args.candidate)
    rng = random.Random(77105)
    sizes = [0, 1, 8, 32, 48, 80, 128, 300, 750, 4096]
    for index in range(2500):
        messages = []
        for _ in range(rng.randrange(50)):
            role = rng.choice(["system", "user", "assistant", "assistant", "tool", "tool", "OTHER"])
            body = rng.choice([None, "", "\n\t", "latin", "工具结束", "😀🛠", "📍"])
            content = body * rng.choice(sizes) if body is not None else None
            if content and rng.random() < 0.25:
                content = [{"type": "text", "text": content}, {"type": "reasoning", "reasoning": " 解释 "}]
            message = {"role": role, "content": content}
            if role == "assistant" and rng.random() < 0.25:
                message["tool_calls"] = [{"function": {"name": "search"}}]
            messages.append(message)
        flags = ([False], [False])
        caps = [rng.choice(sizes) for _ in range(3)]
        options = dict(include_system_in_first_user=rng.choice([True, False]),
                       history_tool_result_max_chars=caps[0], history_max_assistant_trace_chars=caps[1],
                       history_max_user_chars=caps[2], history_compress_head_ratio=rng.uniform(0.1, 0.9))
        expected = baseline(messages, **options, compressed_ref=flags[0])
        actual = candidate(messages, **options, compressed_ref=flags[1])
        assert expected == actual and flags[0] == flags[1], index
    print("2,500 seeded conversations matched, including compression flags")


if __name__ == "__main__":
    main()
