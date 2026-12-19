# Adapted from QwenAudio/Qwen-Audio-Jev (02cac32); see LICENSE-Jev.txt.
"""Typed request/response validation without model or runtime dependencies."""

import json
import math
import wave
from pathlib import Path

from .variants import normalize_variant


MODEL = "qwen-audio-jev"
SYSTEM = "You are an audio decision model. Base each answer on the supplied audio."
DECISION_TOKEN = "<decide>"
STREAMING_DECISION_TOKEN = "<decide_streaming>"


def decision_token_id(tokenizer, token=DECISION_TOKEN):
    encoded = tokenizer(token, add_special_tokens=False)["input_ids"]
    marker = tokenizer.get_vocab().get(token)
    if marker is None or encoded != [marker] or marker == tokenizer.unk_token_id:
        raise ValueError(
            f"The checkpoint tokenizer must encode {token} as one trained token; "
            "use the tokenizer supplied with the aligned Jev checkpoint"
        )
    return marker


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def criteria_for(task, value):
    if task == "choice":
        if isinstance(value, list):
            if not all(isinstance(x, str) for x in value) or len(set(value)) != len(value):
                raise ValueError("Choice options must be distinct strings")
            value = {x: x for x in value}
        if not isinstance(value, dict) or not 2 <= len(value) <= 64:
            raise ValueError("Choice criteria must contain 2–64 options")
        if not all(
            isinstance(k, str) and k.strip() and (v is None or isinstance(v, str) and v.strip())
            for k, v in value.items()
        ):
            raise ValueError("Choice criteria must map nonempty option names to descriptions or null")
    elif task == "noul":
        named = (
            isinstance(value, dict)
            and set(value) == {"true", "false"}
            and all(isinstance(x, str) and x.strip() for x in value.values())
        )
        numeric = isinstance(value, list) and value == [0, 1] and not any(isinstance(x, bool) for x in value)
        if not named and not numeric:
            raise ValueError("Noul criteria must be [0,1] or a true/false description object")
    elif task == "score":
        if not isinstance(value, list) or not 2 <= len(value) <= 10:
            raise ValueError("Score criteria must contain 2–10 ordered level descriptions")
        if not all(isinstance(x, str) and x.strip() for x in value) or len(set(value)) != len(value):
            raise ValueError("Score levels must be distinct nonempty strings, ordered low to high")
    else:
        raise ValueError("Task must be choice, noul, or score")
    return value


def _aliased(data, name, alias, default=None):
    if name in data and alias in data and data[name] != data[alias]:
        raise ValueError(f"Conflicting {name!r} and {alias!r}")
    return data.get(name, data.get(alias, default))


def score_values_for(task, criteria, values):
    """Require an explicit numerical scale; never parse numbers from labels."""
    if task != "score" or not isinstance(values, list) or len(values) != len(criteria):
        raise ValueError("score_values requires one numerical value per Score level")
    try:
        valid = all(type(x) in (int, float) and math.isfinite(x) for x in values)
    except OverflowError:
        valid = False
    if not valid or any(a >= b for a, b in zip(values, values[1:])):
        raise ValueError("score_values must be finite numbers in strictly increasing order")
    return list(values)


def normalize_request(data, base_dir=None):
    """Normalize one simple request; relative audio paths use ``base_dir``.

    This is the external API schema. The runtime's packed carrier format is an
    implementation detail and is not accepted as a user request.
    """
    if not isinstance(data, dict):
        raise ValueError("A request must be a JSON object")
    allowed = {
        "task",
        "type",
        "question",
        "instructions",
        "criteria",
        "range",
        "audio",
        "audio_roles",
        "question_id",
        "score_values",
        "streaming",
        "pad_final_chunk",
    }
    extra = set(data) - allowed
    if extra:
        raise ValueError("Unknown request fields: " + ", ".join(sorted(map(str, extra))))
    task = _aliased(data, "task", "type")
    question = _aliased(data, "question", "instructions")
    criteria = _aliased(data, "criteria", "range", [0, 1] if task == "noul" else None)
    audios = data.get("audio")
    if isinstance(audios, str):
        audios = [audios]
    if not isinstance(audios, list):
        raise ValueError("audio must be a local file path or a list of 1–2 local file paths")
    root = Path(base_dir).expanduser().resolve() if base_dir is not None else Path.cwd()
    resolved = []
    for audio in audios:
        if not isinstance(audio, str) or not audio.strip():
            raise ValueError("Audio path must be nonempty")
        if "://" not in audio:
            path = Path(audio).expanduser()
            audio = str((path if path.is_absolute() else root / path).resolve())
        resolved.append(audio)
    roles = data.get("audio_roles")
    if roles is not None and not isinstance(roles, list):
        raise ValueError("audio_roles must be a list")
    request = {
        "task": task,
        "question": question,
        "criteria": criteria,
        "audio": resolved,
        "audio_roles": roles,
        "question_id": data.get("question_id", "q1"),
    }
    streaming = data.get("streaming", False)
    if type(streaming) is not bool:
        raise ValueError("streaming must be a boolean")
    if streaming:
        if len(resolved) != 1:
            raise ValueError("Streaming requires exactly one audio stream")
        request["streaming"] = True
    padding = data.get("pad_final_chunk", False)
    if type(padding) is not bool or padding and not streaming:
        raise ValueError("pad_final_chunk must be a boolean and requires streaming")
    if padding:
        request["pad_final_chunk"] = True
    # Validate now, before a run directory, checkpoint read, or GPU process exists.
    make_request(task, question, criteria, resolved, request["question_id"], roles, streaming=streaming)
    request["criteria"] = criteria_for(task, criteria)
    if "score_values" in data:
        request["score_values"] = score_values_for(task, request["criteria"], data["score_values"])
    if roles is None:
        request["audio_roles"] = ["input"] * len(resolved)
    return request


def make_request(task, question, criteria, audios, qid="q1", audio_roles=None, *, streaming=False):
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be nonempty")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError("Question ID must be nonempty")
    if not isinstance(audios, (list, tuple)) or not 1 <= len(audios) <= 2:
        raise ValueError("Exactly 1 or 2 audio attachments are required")
    if audio_roles is None:
        audio_roles = ["input"] * len(audios)
    if len(audio_roles) != len(audios) or any(x not in {"input", "reference", "comparison"} for x in audio_roles):
        raise ValueError("Audio roles must match the attachment count")
    criteria = criteria_for(task, criteria)
    references, state, audio_spans = {}, [], []
    for i, audio in enumerate(audios):
        if not isinstance(audio, str) or not audio.strip():
            raise ValueError("Audio path must be nonempty")
        if "://" in audio:
            raise ValueError("Audio must be a local file path")
        path = Path(audio).expanduser().resolve()
        if not path.is_file() or path.stat().st_size <= 0:
            raise ValueError(f"Local audio file is missing or empty: {path}")
        audio = str(path)
        duration = -1.0
        try:
            with wave.open(audio) as wav:
                duration = wav.getnframes() / wav.getframerate()
        except (wave.Error, EOFError):
            # The audio frontend verifies decoding during --check-inputs.
            pass
        references[str(i)] = {"path": audio, "start": 0, "duration": duration, "token_mode": "c"}
        state.append({"id": f"audio_{i}", "role": audio_roles[i]})
        audio_spans.append(f"<|audio_start|><|FUNAUDIO:{i}|><|audio_end|>")
    return _prompt_bundle(task, question, criteria, qid, state, references, audio_spans, streaming=streaming)


def _prompt_bundle(task, question, criteria, qid, state, references, audio_spans, *, streaming=False):
    """Shared prompt construction for file requests and incoming waveform sessions."""
    if not isinstance(question, str) or not question.strip():
        raise ValueError("Question must be nonempty")
    if not isinstance(qid, str) or not qid.strip():
        raise ValueError("Question ID must be nonempty")
    criteria = criteria_for(task, criteria)
    request_criteria = (
        {"true": "The proposition in the question is true.", "false": "The proposition in the question is false."}
        if task == "noul" and criteria == [0, 1]
        else criteria
    )
    if streaming:
        if len(state) != 1:
            raise ValueError("Streaming requires exactly one audio stream")
        if task == "noul" and criteria == [0, 1]:
            request_criteria = {
                "true": "The proposition is supported by the audio.",
                "false": "The proposition is not supported by the audio.",
            }
        elif task == "score":
            request_criteria = {str(i): value for i, value in enumerate(criteria)}
    question_data = {"type": task, "instructions": question, "criteria": request_criteria}
    request = {"state": {"audio": state}, "model": MODEL, "questions": {qid: question_data}}
    request_text = compact(request)
    if any(marker in request_text for marker in (DECISION_TOKEN, STREAMING_DECISION_TOKEN)):
        raise ValueError("Request text must not contain reserved decision tokens")
    # Keep a schema-only placeholder for request introspection; it is never tokenized.
    placeholder = answer_for(task, criteria, 0.5 if task == "noul" else [1 / len(criteria)] * len(criteria))
    response = {"model": MODEL, "answers": {qid: placeholder}}
    example = {
        "messages": [
            {"role": "system", "content": SYSTEM + "\n\n" + request_text},
            {
                "role": "user",
                "audios": references,
                "content": "<|audio_start|>" if streaming else "".join(audio_spans) + DECISION_TOKEN,
            },
            {"role": "assistant", "content": compact(response)},
        ],
        "extra": {
            "primitive": task,
            "task": "user_inference",
            "task_family": "inference",
            "label_source": "eval_unlabeled_placeholder",
            "gold_status": "UNLABELED",
            "use_chat_template": True,
        },
    }
    return {"request": request, "example": example, "question_id": qid}


def bundle_for(request):
    bundle = make_request(
        request["task"],
        request["question"],
        request["criteria"],
        request["audio"],
        request["question_id"],
        request["audio_roles"],
        streaming=request.get("streaming", False),
    )
    if request.get("streaming"):
        bundle["streaming"] = True
    if "score_values" in request:
        # Output metadata stays outside the model prompt and packed example.
        bundle["score_values"] = score_values_for(request["task"], request["criteria"], request["score_values"])
    return bundle


def validation_report(request):
    report = {
        "status": "VALIDATED",
        "question_id": request["question_id"],
        "task": request["task"],
        "audio_count": len(request["audio"]),
        "audio": request["audio"],
        "audio_roles": request["audio_roles"],
        "criteria": request["criteria"],
        "note": "Protocol/path check only; audio decoding and model execution were not tested.",
    }
    if "score_values" in request:
        report["score_values"] = request["score_values"]
    if request.get("streaming"):
        report.update(streaming=True, chunk_samples=2560, sample_rate=16000, chunk_ms=160)
    return report


def answer_for(task, criteria, probabilities, *, score_values=None):
    if score_values is not None:
        score_values = score_values_for(task, criteria, score_values)
    if task == "noul":
        if isinstance(probabilities, bool):
            raise ValueError("Noul output must be a numerical probability, not a boolean")
        value = float(probabilities)
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Invalid Noul output")
        return {"type": "noul", "noul": value}
    if any(isinstance(x, bool) for x in probabilities):
        raise ValueError("Probabilities must be numbers, not booleans")
    p = [float(x) for x in probabilities]
    if len(p) != len(criteria) or any(not math.isfinite(x) or not 0 <= x <= 1 for x in p):
        raise ValueError("Invalid probability vector")
    if abs(sum(p) - 1) > 1e-5:
        raise ValueError("Probability vector must sum to one")
    if task == "choice":
        names = list(criteria)
        return {
            "type": "choice",
            "choice": names[max(range(len(p)), key=p.__getitem__)],
            "probabilities": dict(zip(names, p)),
        }
    if task != "score":
        raise ValueError("Unsupported task")
    answer = {
        "type": "score",
        "score": sum(i * x for i, x in enumerate(p)),
        "legend": {str(i): name for i, name in enumerate(criteria)},
        "probabilities": {str(i): x for i, x in enumerate(p)},
    }
    if score_values is not None:
        mapped = sum(value * probability for value, probability in zip(score_values, p))
        if not math.isfinite(mapped):
            raise ValueError("Mapped Score is not finite")
        answer["mapped_score"] = mapped
        answer["score_mapping"] = {
            "values": {str(i): value for i, value in enumerate(score_values)},
            "formula": "mapped_score = sum(probabilities[i] * values[i])",
        }
    return answer


def _response_model(bundle):
    variant = bundle.get("checkpoint", {}).get("variant")
    if variant is None:
        return MODEL
    return normalize_variant(variant)


def response_for(bundle, probabilities):
    qid = bundle["question_id"]
    question = bundle["request"]["questions"][qid]
    criteria = (
        list(question["criteria"].values())
        if question["type"] == "score" and isinstance(question["criteria"], dict)
        else question["criteria"]
    )
    return {
        "model": _response_model(bundle),
        "answers": {
            qid: answer_for(question["type"], criteria, probabilities, score_values=bundle.get("score_values"))
        },
    }


def validate_response(bundle, response):
    """Reject malformed, mismatched or non-finite backend results."""
    qid = bundle["question_id"]
    question = bundle["request"]["questions"][qid]
    if not isinstance(response, dict) or response.get("model") != _response_model(bundle):
        raise ValueError("Backend returned an unexpected model/response object")
    if not isinstance(response.get("answers"), dict) or set(response["answers"]) != {qid}:
        raise ValueError("Backend response question ID differs from the request")
    answer = response["answers"][qid]
    if not isinstance(answer, dict) or answer.get("type") != question["type"]:
        raise ValueError("Backend response task differs from the request")
    if question["type"] == "noul":
        probabilities = answer.get("noul")
    else:
        stored = answer.get("probabilities")
        keys = (
            list(question["criteria"])
            if question["type"] == "choice"
            else [str(i) for i in range(len(question["criteria"]))]
        )
        if not isinstance(stored, dict) or set(stored) != set(keys):
            raise ValueError("Backend returned probabilities for incorrect outcomes")
        probabilities = [stored[key] for key in keys]
    expected = response_for(bundle, probabilities)
    if answer != expected["answers"][qid]:
        raise ValueError("Backend response value disagrees with its probabilities/criteria")
    return response


def stream_step_for(bundle, probability, step, end_sample, *, padded_samples=0):
    response = response_for(bundle, probability)
    result = {"step": step, "end_sample": end_sample, "time_seconds": end_sample / 16000, "response": response}
    answer = response["answers"][bundle["question_id"]]
    if answer["type"] == "score":
        # Native streaming evaluation classifies the SNR level by argmax.
        values = answer["probabilities"]
        result["score_level"] = max(range(len(values)), key=lambda i: values[str(i)])
    if padded_samples:
        result["padded_samples"] = padded_samples
    return result


def stream_response_for(bundle, probabilities, samples):
    count = (samples + 2559) // 2560
    if samples <= 0 or len(probabilities) != count:
        raise ValueError("Streaming probabilities do not match the audio chunk count")
    steps = []
    for i, probability in enumerate(probabilities, 1):
        end = min(i * 2560, samples)
        steps.append(
            stream_step_for(bundle, probability, i, end, padded_samples=count * 2560 - samples if i == count else 0)
        )
    return {
        "streaming": True,
        "sample_rate": 16000,
        "chunk_samples": 2560,
        "audio_samples": samples,
        "padded_samples": count * 2560 - samples,
        "steps": steps,
    }


def validate_stream_response(bundle, response):
    if not isinstance(response, dict) or response.get("streaming") is not True:
        raise ValueError("Expected a streaming response")
    samples = response.get("audio_samples")
    if type(samples) is not int or samples <= 0:
        raise ValueError("Invalid streaming audio sample count")
    probabilities = []
    qid = bundle["question_id"]
    question = bundle["request"]["questions"][qid]
    for step in response.get("steps", []):
        answer = validate_response(bundle, step["response"])["answers"][qid]
        probabilities.append(answer["noul"] if question["type"] == "noul" else list(answer["probabilities"].values()))
    if response != stream_response_for(bundle, probabilities, samples):
        raise ValueError("Streaming timestamps or chunk metadata are inconsistent")
    return response
