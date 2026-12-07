#!/usr/bin/env python3
"""
MSA Orchestrator — top-level CLI tying together the three MSA tools:

  msa_modular_converter.py    modular_*.py → .msa
  msa_modeling_converter.py   modeling_*.py → .msa (no modular source)
  msa_compiler.py             .msa → runnable PyTorch classes

Usage:
  python utils/msa_orchestrator.py convert modular_ergo.py -o ergo.msa
  python utils/msa_orchestrator.py convert modeling_ergo.py -o ergo.msa
  python utils/msa_orchestrator.py compile ergo.msa --test
  python utils/msa_orchestrator.py pipeline modular_ergo.py --test
  python utils/msa_orchestrator.py diff reference.msa generated.msa
"""

import difflib
import os
import re
import sys
from typing import Callable


# ── Routing helpers ───────────────────────────────────────────────────────────


def _is_modular(path: str) -> bool:
    return os.path.basename(path).startswith("modular_")


def _is_modeling(path: str) -> bool:
    return os.path.basename(path).startswith("modeling_")


# ── Conversion ────────────────────────────────────────────────────────────────


def _convert_modular(input_path: str, section: str | None = None) -> str:
    from msa_modular_converter import convert_modular_to_msa

    print(f"[1/1] Converting modular file: {input_path}")
    msa = convert_modular_to_msa(input_path)
    if section:
        msa = _filter_section(msa, section)
    return msa


def _convert_modeling(input_path: str, section: str | None = None) -> str:
    from msa_modeling_converter import convert_modeling_to_msa

    print(f"[1/1] Converting modeling file: {input_path}")
    print("       (discovering parent classes via pattern matching...)")
    msa = convert_modeling_to_msa(input_path, verbose=True)
    if section:
        msa = _filter_section(msa, section)
    return msa


def _filter_section(msa: str, target: str) -> str:
    """Keep only sections whose header contains `target`."""
    sections = msa.split("\n\n")
    matching = [s for s in sections if s.strip().startswith("[") and target in s.split("\n")[0]]
    if not matching:
        print(f"Warning: no section matching '{target}' found.", file=sys.stderr)
        return msa
    return "\n\n".join(matching)


# ── Compilation ───────────────────────────────────────────────────────────────


def _compile_msa(msa_path: str) -> dict[str, type]:
    from msa_compiler import compile_msa

    print(f"[1/1] Compiling MSA: {msa_path}")
    compiled = compile_msa(msa_path)
    print(f"       Compiled {len(compiled)} classes: {', '.join(compiled.keys())}")
    return compiled


def _test_model(compiled: dict[str, type]):
    """Run a dummy forward pass on the compiled model."""
    import torch

    print("[test] Running dummy forward pass...")

    # Find the top-level model class (ForCausalLM or similar)
    model_cls = None
    for cls in compiled.values():
        if hasattr(cls, "lm_head") or "ForCausalLM" in cls.__name__ or "Model" in cls.__name__:
            model_cls = cls
            break
    if model_cls is None:
        # Just take the last compiled class
        model_cls = list(compiled.values())[-1]

    print(f"       Using class: {model_cls.__name__}")

    # Build a minimal config
    config_cls = None
    for cls in compiled.values():
        if "Config" in cls.__name__:
            config_cls = cls
            break

    try:
        if config_cls is not None:
            config = config_cls()
        else:
            # Try to resolve from transformers
            from transformers import AutoConfig
            config = AutoConfig.from_pretrained("hf-internal-testing/tiny-random-GPT2")

        config.hidden_size = 64
        config.num_attention_heads = 2
        config.num_hidden_layers = 2
        config.num_key_value_heads = 2
        # Set vocab_size if present
        for attr in ("vocab_size", "intermediate_size"):
            if hasattr(config, attr):
                setattr(config, attr, max(getattr(config, attr), 64))

        model = model_cls(config)
        model.eval()

        batch_size, seq_len = 2, 8
        input_ids = torch.randint(0, getattr(config, "vocab_size", 1000), (batch_size, seq_len))
        with torch.no_grad():
            output = model(input_ids)
            loss = output.loss if hasattr(output, "loss") else output.logits.sum()
        print(f"       ✓ Forward pass OK — loss: {loss.item():.4f}")
    except Exception as e:
        print(f"       ✗ Forward pass failed: {e}", file=sys.stderr)
        raise


# ── Diff ──────────────────────────────────────────────────────────────────────


def _parse_msa_sections(msa_text: str) -> dict[str, str]:
    """Parse .msa text into {section_name: full_section_text}."""
    sections = {}
    current = []
    current_name = "_header"
    for line in msa_text.split("\n"):
        if line.strip().startswith("[") and line.strip().endswith("]"):
            if current:
                sections[current_name] = "\n".join(current)
            current = [line]
            current_name = line.strip()
        else:
            current.append(line)
    if current:
        sections[current_name] = "\n".join(current)
    return sections


def _diff_msa(file_a: str, file_b: str):
    """Compare two .msa files section by section."""
    with open(file_a, "r", encoding="utf-8") as f:
        text_a = f.read()
    with open(file_b, "r", encoding="utf-8") as f:
        text_b = f.read()

    secs_a = _parse_msa_sections(text_a)
    secs_b = _parse_msa_sections(text_b)

    all_names = set(secs_a.keys()) | set(secs_b.keys())

    for name in sorted(all_names):
        in_a = name in secs_a
        in_b = name in secs_b

        if in_a and not in_b:
            print(f"  - {name}  (removed)")
        elif not in_a and in_b:
            print(f"  + {name}  (added)")
        elif secs_a[name] != secs_b[name]:
            a_lines = secs_a[name].splitlines(keepends=True)
            b_lines = secs_b[name].splitlines(keepends=True)
            diff = difflib.unified_diff(a_lines, b_lines, fromfile=f"a/{name}", tofile=f"b/{name}")
            sys.stdout.writelines(diff)
        else:
            print(f"  = {name}  (identical)")


# ── CLI ───────────────────────────────────────────────────────────────────────


def _build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="MSA Orchestrator — convert modular/modeling files to .msa, compile, test, and diff.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # convert
    conv = sub.add_parser("convert", help="Convert modular_*.py or modeling_*.py to .msa")
    conv.add_argument("input", help="Path to modular_*.py or modeling_*.py")
    conv.add_argument("-o", "--output", help="Output .msa path (default: stdout)")
    conv.add_argument("--section", help="Only output a specific class section")

    # compile
    comp = sub.add_parser("compile", help="Compile .msa to runnable PyTorch classes")
    comp.add_argument("input", help="Path to .msa file")
    comp.add_argument("--test", action="store_true", help="Run a dummy forward pass after compiling")

    # pipeline
    pipe = sub.add_parser("pipeline", help="Convert → compile → test in one shot")
    pipe.add_argument("input", help="Path to modular_*.py or modeling_*.py")
    pipe.add_argument("-o", "--output", help="Output .msa path (default: auto-generated in /tmp)")
    pipe.add_argument("--section", help="Only process a specific class section")
    pipe.add_argument("--test", action="store_true", help="Run a dummy forward pass (default: True)")
    pipe.add_argument("--no-test", dest="test", action="store_false", help="Skip the forward pass test")

    # diff
    diff = sub.add_parser("diff", help="Compare two .msa files section by section")
    diff.add_argument("file_a", help="Reference .msa file")
    diff.add_argument("file_b", help="Generated .msa file")

    return parser


def main():
    args = _build_parser().parse_args()

    if args.command == "convert":
        print(f"MSA convert: {args.input}")
        input_path = os.path.abspath(args.input)

        if not os.path.exists(input_path):
            print(f"Error: file not found: {args.input}", file=sys.stderr)
            sys.exit(1)

        if _is_modular(input_path):
            msa = _convert_modular(input_path, section=args.section)
        elif _is_modeling(input_path):
            msa = _convert_modeling(input_path, section=args.section)
        else:
            print(
                f"Error: cannot determine input type. File must start with 'modular_' or 'modeling_'.",
                file=sys.stderr,
            )
            sys.exit(1)

        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(msa)
            print(f"Wrote {args.output}")
        else:
            print(msa)

    elif args.command == "compile":
        print(f"MSA compile: {args.input}")

        if not os.path.exists(args.input):
            print(f"Error: file not found: {args.input}", file=sys.stderr)
            sys.exit(1)

        compiled = _compile_msa(args.input)
        if args.test:
            _test_model(compiled)

    elif args.command == "pipeline":
        print(f"MSA pipeline: {args.input}")
        input_path = os.path.abspath(args.input)

        if not os.path.exists(input_path):
            print(f"Error: file not found: {args.input}", file=sys.stderr)
            sys.exit(1)

        # Step 1: Convert
        if _is_modular(input_path):
            msa = _convert_modular(input_path, section=args.section)
        elif _is_modeling(input_path):
            msa = _convert_modeling(input_path, section=args.section)
        else:
            print(
                f"Error: cannot determine input type. File must start with 'modular_' or 'modeling_'.",
                file=sys.stderr,
            )
            sys.exit(1)

        # Step 2: Write MSA
        output_path = args.output
        if output_path is None:
            import tempfile
            base = os.path.basename(input_path).replace("modular_", "").replace("modeling_", "").replace(".py", "")
            output_path = os.path.join(tempfile.gettempdir(), f"{base}.msa")

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(msa)
        print(f"[2/3] Wrote MSA to {output_path}")

        # Step 3: Compile
        compiled = _compile_msa(output_path)
        print(f"[3/3] Compile done — {len(compiled)} classes ready")

        # Step 4: Test
        if args.test:
            _test_model(compiled)

        print(f"\nPipeline complete. MSA: {output_path}")

    elif args.command == "diff":
        print(f"MSA diff: {args.file_a} vs {args.file_b}")

        for path in (args.file_a, args.file_b):
            if not os.path.exists(path):
                print(f"Error: file not found: {path}", file=sys.stderr)
                sys.exit(1)

        _diff_msa(args.file_a, args.file_b)


if __name__ == "__main__":
    main()
