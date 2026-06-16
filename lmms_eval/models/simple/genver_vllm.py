import base64
import gc
import json
import os
import re
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from accelerate import Accelerator, DistributedType
from loguru import logger as eval_logger
from PIL import Image
from tqdm import tqdm

from lmms_eval import utils
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model

try:
    from vllm import LLM, SamplingParams
except ImportError:
    LLM = None
    SamplingParams = None


LOGIC_STEP_EDIT_PATTERN = re.compile(r"(?i)^EDIT_STEP\s+(?P<idx>\d+)\s*:\s*(?P<body>.+)$")
REASON_BLOCK_PATTERN = re.compile(r"(?is)<reason>\s*(?P<body>.*?)\s*</reason>")
REASON_STEP_LINE_PATTERN = re.compile(r"^\s*(?P<idx>\d+)\.\s*(?P<body>.+?)\s*$")


@register_model("genver_vllm")
class GenVerVLLM(lmms):
    """
    GenVer evaluation model.

    The loop is:
    query -> draft <reason>/<answer> -> logic self-verifier feedback -> rewritten <reason>/<answer>.
    It uses implicit grounding in the model's reasoning and does not run an explicit box verifier.
    """

    def __init__(
        self,
        model: str = "Qwen/Qwen3-VL-4B-Instruct",
        tensor_parallel_size: int = 1,
        data_parallel_size: int = 1,
        gpu_memory_utilization: float = 0.8,
        batch_size: Optional[Union[int, str]] = 1,
        instruction_mode: str = "box",
        max_image_side: int = 768,
        generation_chunk_max_new_tokens: int = 768,
        logic_verifier_rounds: int = 1,
        logic_verifier_max_new_tokens: int = 128,
        logic_verifier_max_step_edits: int = 2,
        logic_self_verifier_prompt_path: Optional[str] = None,
        generation_greedy: Union[bool, str, int, float] = False,
        generation_temperature: float = 0.7,
        generation_top_p: float = 0.8,
        generation_top_k: int = 20,
        generation_repetition_penalty: float = 1.0,
        generation_presence_penalty: float = 1.5,
        generation_frequency_penalty: float = 0.0,
        trust_remote_code: Optional[bool] = True,
        chat_template: Optional[str] = None,
        min_image_pixels: int = 28,
        seed: int = 1,
        disable_log_stats: bool = False,
        **kwargs,
    ) -> None:
        super().__init__()
        if LLM is None or SamplingParams is None:
            raise ImportError("vllm is not installed. Please install vllm to use genver_vllm.")

        if instruction_mode.lower() != "box":
            raise ValueError(f"Only box mode is supported; got instruction_mode={instruction_mode}")

        for key, value in kwargs.items():
            if isinstance(value, str) and value.strip().startswith("{") and value.strip().endswith("}"):
                try:
                    kwargs[key] = json.loads(value)
                except json.JSONDecodeError:
                    eval_logger.warning(f"Failed to parse JSON-like string for argument '{key}': {value}")

        self.model_name = model
        self.pretrained = model
        self.chat_template = self._load_chat_template(chat_template)
        self.min_image_pixels = int(min_image_pixels)
        self._enforce_image_resize = self._is_qwen_vl_model(model)

        accelerator = Accelerator()
        if accelerator.num_processes > 1:
            assert accelerator.distributed_type in [
                DistributedType.FSDP,
                DistributedType.MULTI_GPU,
                DistributedType.DEEPSPEED,
            ], "Unsupported distributed type provided. Only DDP and FSDP are supported."
            self.accelerator = accelerator
            if self.accelerator.is_local_main_process:
                eval_logger.info(f"Using {accelerator.num_processes} devices with data parallelism")
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes
        else:
            self.accelerator = accelerator
            self._rank = self.accelerator.local_process_index
            self._world_size = self.accelerator.num_processes

        if data_parallel_size > 1:
            assert tensor_parallel_size == 1, "Data parallelism is not supported with tensor parallelism for vllm."
        if accelerator.num_processes > 1:
            kwargs["distributed_executor_backend"] = "external_launcher"

        os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
        self.client = LLM(
            model=self.model_name,
            tensor_parallel_size=tensor_parallel_size,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=trust_remote_code,
            disable_log_stats=disable_log_stats,
            seed=seed,
            **kwargs,
        )

        self._config = None
        self._tokenizer = None
        self._device = self.accelerator.device
        self._max_length = 2048
        self.batch_size_per_gpu = int(batch_size)
        self.max_image_side = int(max_image_side)
        self.seed = int(seed)

        self.generation_chunk_max_new_tokens = int(generation_chunk_max_new_tokens)
        self.logic_verifier_rounds = max(0, int(logic_verifier_rounds))
        self.logic_verifier_max_new_tokens = int(logic_verifier_max_new_tokens)
        self.logic_verifier_max_step_edits = int(logic_verifier_max_step_edits)

        self.generation_greedy = self._coerce_bool(generation_greedy)
        self.generation_temperature = float(generation_temperature)
        self.generation_top_p = float(generation_top_p)
        self.generation_top_k = int(generation_top_k)
        self.generation_repetition_penalty = float(generation_repetition_penalty)
        self.generation_presence_penalty = float(generation_presence_penalty)
        self.generation_frequency_penalty = float(generation_frequency_penalty)

        if logic_self_verifier_prompt_path is None:
            prompt_file = Path(__file__).resolve().parents[3] / "prompts" / "genver_logic_self_verifier.txt"
        else:
            prompt_file = Path(logic_self_verifier_prompt_path)
        if not prompt_file.exists():
            raise FileNotFoundError(f"Logic self-verifier prompt file not found: {prompt_file}")
        self.logic_self_verifier_template = prompt_file.read_text(encoding="utf-8").strip()
        if not self.logic_self_verifier_template:
            raise ValueError(f"Logic self-verifier prompt file is empty: {prompt_file}")

    @property
    def config(self):
        return self._config

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def model(self):
        return self.client

    @property
    def eot_token_id(self):
        return None

    @property
    def max_length(self):
        return self._max_length

    @property
    def batch_size(self):
        return self.batch_size_per_gpu

    @property
    def device(self):
        return self._device

    @property
    def rank(self):
        return self._rank

    @property
    def world_size(self):
        return self._world_size

    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("Loglikelihood is not implemented for GenVerVLLM")

    def _coerce_bool(self, value: Union[bool, str, int, float]) -> bool:
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return value != 0
        normalized = value.strip().lower()
        return normalized not in {"0", "false", "no", "off", ""}

    def _cleanup_after_sample(self) -> None:
        gc.collect()

    def _load_chat_template(self, chat_template: Optional[str]) -> Optional[str]:
        if chat_template is None:
            return None
        if os.path.sep in chat_template or chat_template.endswith((".jinja", ".jinja2", ".j2")):
            if not os.path.isfile(chat_template):
                raise FileNotFoundError(f"Chat template file not found: {chat_template}")
            with open(chat_template, "r", encoding="utf-8") as handle:
                return handle.read()
        return chat_template

    def _is_qwen_vl_model(self, model: str) -> bool:
        qwen_vl_patterns = ["qwen2-vl", "qwen2.5-vl", "qwen3-vl"]
        return any(pattern in model.lower() for pattern in qwen_vl_patterns)

    def _maybe_resize_image(self, img: Image.Image) -> Image.Image:
        if self.min_image_pixels <= 0:
            return img
        if min(img.size) <= 0:
            raise ValueError(f"Invalid image dimensions: {img.size}")
        if not self._enforce_image_resize or min(img.size) >= self.min_image_pixels:
            return img
        scale = self.min_image_pixels / min(img.size)
        new_size = tuple(int(dim * scale) for dim in img.size)
        return img.resize(new_size, Image.BICUBIC)

    def _encode_image(self, image: Image.Image) -> str:
        img = self._maybe_resize_image(image)
        buffer = BytesIO()
        img.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")

    def _resize_longest_side(self, image: Image.Image, longest_side: int) -> Image.Image:
        width, height = image.size
        if max(width, height) <= longest_side:
            return image
        if width >= height:
            new_width = longest_side
            new_height = int(round(height * (longest_side / width)))
        else:
            new_height = longest_side
            new_width = int(round(width * (longest_side / height)))
        return image.resize((new_width, new_height), Image.BICUBIC)

    def _build_messages(self, context: str, visual: Optional[Union[List[object], object]]) -> List[Dict[str, object]]:
        content_parts: List[Dict[str, object]] = []
        if visual is not None:
            visual_items = visual if isinstance(visual, (list, tuple)) else [visual]
            for item in visual_items:
                if isinstance(item, Image.Image):
                    resized = self._resize_longest_side(item.convert("RGB"), self.max_image_side)
                    encoded = self._encode_image(resized)
                    content_parts.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{encoded}"}})
                else:
                    eval_logger.warning(f"Unsupported visual type: {type(item)}")
        content_parts.append({"type": "text", "text": context})
        return [{"role": "user", "content": content_parts}]

    def _build_sampling_params(
        self,
        *,
        max_tokens: int,
        stop_sequences: Optional[List[str]] = None,
    ) -> Dict[str, object]:
        params: Dict[str, object] = {"max_tokens": int(max_tokens), "seed": self.seed}
        if self.generation_greedy:
            params["temperature"] = 0.0
            params["top_p"] = 1.0
        else:
            params["temperature"] = self.generation_temperature
            params["top_p"] = self.generation_top_p
            params["top_k"] = self.generation_top_k
            params["repetition_penalty"] = self.generation_repetition_penalty
            params["presence_penalty"] = self.generation_presence_penalty
            params["frequency_penalty"] = self.generation_frequency_penalty
        if stop_sequences:
            params["stop"] = stop_sequences
        return params

    def _generate_once(
        self,
        messages: List[Dict[str, object]],
        gen_kwargs: Dict[str, object],
        stop_sequences: Optional[List[str]] = None,
        max_new_tokens: int = 256,
    ) -> Tuple[str, int]:
        del gen_kwargs
        params = self._build_sampling_params(max_tokens=max_new_tokens, stop_sequences=stop_sequences)
        sampling_params = SamplingParams(**params)
        if self.chat_template is not None:
            response = self.client.chat(sampling_params=sampling_params, messages=[messages], chat_template=self.chat_template)
        else:
            response = self.client.chat(sampling_params=sampling_params, messages=[messages])
        if not response:
            return "", 0
        output = response[0].outputs[0]
        decoded = output.text
        token_count = len(getattr(output, "token_ids", []) or [])
        if stop_sequences:
            stop_index = None
            stop_token = None
            for sequence in stop_sequences:
                idx = decoded.find(sequence)
                if idx != -1 and (stop_index is None or idx < stop_index):
                    stop_index = idx
                    stop_token = sequence
            if stop_index is not None and stop_token is not None:
                decoded = decoded[: stop_index + len(stop_token)]
            else:
                stop_reason = getattr(output, "stop_reason", None)
                if isinstance(stop_reason, str) and stop_reason in stop_sequences:
                    decoded = f"{decoded}{stop_reason}"
        return decoded, token_count

    def _build_initial_answer_prompt(self, query: str) -> str:
        query_text = query.strip()
        return (
            f"{query_text}\n\n"
            "Please answer the query by first reasoning inside <reason> tags with numbered steps "
            "(1., 2., 3., ... one step per line), then putting ONLY your final answer inside <answer>. "
            "Use the answer type required by the question: option text when options are provided, a single number "
            "for quantitative questions, and yes/no only for explicit binary questions. "
            "Do not answer unknown/impossible; provide your best estimate. "
            "For counting questions, count only clearly visible instances once; do not infer hidden or distant instances. "
            "Output exactly one non-empty and CLOSED numbered <reason>...</reason> and one <answer>...</answer>. "
            "Unless explicitly specified otherwise, assume all metric quantities are 3D and depth-aware. "
            "Do not round answers, express all ratios as unrounded decimals. "
            "Nothing else."
        )

    def _build_logic_self_verifier_prompt(self, query: str, latest_answer_output: str) -> str:
        prompt = self.logic_self_verifier_template.format(
            query=query.strip(),
            answer=str(latest_answer_output or "").strip(),
        )
        count_instruction = self._logic_feedback_count_instruction()
        if count_instruction:
            return f"{prompt}\n\n{count_instruction}"
        return prompt

    def _logic_feedback_count_instruction(self) -> str:
        max_step_edits = int(getattr(self, "logic_verifier_max_step_edits", 2))
        if max_step_edits == 2:
            return ""
        if max_step_edits < 0:
            return (
                "Ignore any earlier refinement-count or EDIT_STEP formatting limit. "
                "Output the full feedback text that fits within the verifier token budget."
            )
        return f"Override any earlier refinement-count limit: output at most {max_step_edits} refinement lines total."

    def _extract_reason_step_indices(self, answer_output: str) -> List[int]:
        cleaned = str(answer_output or "").replace("<|im_end|>", "").strip()
        match = REASON_BLOCK_PATTERN.search(cleaned)
        if match is None:
            return []
        step_indices: List[int] = []
        for raw_line in match.group("body").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            step_match = REASON_STEP_LINE_PATTERN.fullmatch(line)
            if step_match is None:
                continue
            try:
                step_idx = int(step_match.group("idx"))
            except (TypeError, ValueError):
                continue
            if step_idx not in step_indices:
                step_indices.append(step_idx)
        return step_indices

    def _parse_logic_step_edits_optional(self, text: str, current_answer_output: str) -> tuple[str, bool]:
        cleaned = str(text or "").replace("<|im_end|>", "").strip()
        max_step_edits = int(getattr(self, "logic_verifier_max_step_edits", 2))
        if max_step_edits < 0:
            return cleaned, True

        normalized_lines: List[tuple[str, int]] = []
        line_order = 0
        saw_nonempty_line = False
        valid_step_indices = set(self._extract_reason_step_indices(current_answer_output))
        seen: set[str] = set()

        for raw_line in cleaned.splitlines():
            if max_step_edits >= 0 and len(normalized_lines) >= max_step_edits:
                break
            line = raw_line.strip()
            if not line:
                continue
            saw_nonempty_line = True
            line = re.sub(r"^\s*(?:[-*]|\d+[.)])\s*", "", line).strip()
            if not line:
                continue
            if line.lower().startswith("feedback:"):
                line = line.split(":", 1)[1].strip()
                if not line:
                    continue

            reason_match = LOGIC_STEP_EDIT_PATTERN.match(line)
            if reason_match is None:
                continue
            try:
                step_idx = int(reason_match.group("idx"))
            except (TypeError, ValueError):
                continue
            if valid_step_indices and step_idx not in valid_step_indices:
                continue
            body = reason_match.group("body").strip()
            if not body:
                continue
            normalized = f"EDIT_STEP {step_idx}: {body}"
            if normalized in seen:
                continue
            normalized_lines.append((normalized, line_order))
            seen.add(normalized)
            line_order += 1

        normalized_lines.sort(key=lambda item: item[1])
        parse_valid = bool(normalized_lines or not saw_nonempty_line)
        if not normalized_lines:
            return "", parse_valid
        return "\n".join(line for line, _ in normalized_lines), True

    def _build_answer_rewrite_prompt(self, query: str, current_answer_output: str, logic_feedback: str) -> str:
        return (
            f"{query.strip()}\n\n"
            f"Current answer draft:\n{str(current_answer_output or '').strip()}\n\n"
            "I have some feedback for you to incorporate. "
            "Please update the <reason> using the feedback, revising the referenced numbered reasoning steps only, "
            "then output a final <answer> that follows from the updated reasoning.\n"
            f"Feedback:\n{logic_feedback}\n"
            "You MUST update the reasoning to incorporate the feedback. "
            "You MUST keep the <reason> step-indexed with numbered lines (1., 2., 3., ... one step per line). "
            "You MUST then produce the final answer from that updated reasoning. "
            "You MUST incorporate the feedback and MUST NOT make unrelated changes. "
            "Apply the feedback silently: do not mention feedback, instructions, or edits in <reason>. "
            "Keep <reason> concise and non-repetitive. "
            "Use the answer type required by the question: option text when options are provided, a single number "
            "for quantitative questions, and yes/no only for explicit binary questions. "
            "Do not answer unknown/impossible; provide your best estimate. "
            "For counting questions, count only clearly visible instances once; do not infer hidden or distant instances. "
            "Output exactly one non-empty and CLOSED numbered <reason>...</reason> and one <answer>...</answer>. "
            "Unless explicitly specified otherwise, assume all metric quantities are 3D and depth-aware. "
            "Do not round answers, express all ratios as unrounded decimals. Nothing else."
        )

    def generate_until(self, requests: List[Instance]) -> List[str]:
        res = []

        def _collate(x):
            return -len(x[0]), x[0]

        pbar = tqdm(total=len(requests), disable=(self.rank != 0), desc="Model Responding")
        re_ords = utils.Collator([reg.args for reg in requests], _collate, grouping=True)
        chunks = re_ords.get_batched(n=self.batch_size, batch_fn=None)
        self.last_generation_metadata = None
        all_generation_metadata: List[Dict[str, object]] = []

        for chunk in chunks:
            contexts, all_gen_kwargs, doc_to_visual, doc_id, task, split = zip(*chunk)
            if isinstance(contexts, tuple):
                contexts = list(contexts)

            for i, context in enumerate(contexts):
                sample_task = task[i]
                sample_split = split[i]
                sample_doc_id = doc_id[i]
                sample_doc_to_visual = doc_to_visual[i]
                sample_visual = sample_doc_to_visual(self.task_dict[sample_task][sample_split][sample_doc_id])
                sample_gen_kwargs = dict(all_gen_kwargs[i])

                if "<image" in context:
                    context = re.sub(r"<image\s*\d+>", "", context)
                    context = context.replace("<image>", "")

                visuals = sample_visual if isinstance(sample_visual, list) else [sample_visual]
                visuals = [item for item in visuals if item is not None]

                initial_prompt = self._build_initial_answer_prompt(context)
                initial_messages = self._build_messages(initial_prompt, visuals)
                current_answer_output, _ = self._generate_once(
                    initial_messages,
                    sample_gen_kwargs,
                    stop_sequences=["</answer>"],
                    max_new_tokens=max(1, self.generation_chunk_max_new_tokens),
                )
                generation_metadata: Dict[str, object] = {
                    "requested_logic_verifier_rounds": int(self.logic_verifier_rounds),
                    "performed_logic_verifier_rounds": 0,
                    "initial_answer_draft": current_answer_output,
                    "logic_verifier_rounds": [],
                }
                logic_round_records = generation_metadata["logic_verifier_rounds"]
                assert isinstance(logic_round_records, list)

                for round_index in range(1, self.logic_verifier_rounds + 1):
                    round_record: Dict[str, object] = {
                        "round_index": round_index,
                        "answer_before_feedback": current_answer_output,
                    }
                    logic_prompt = self._build_logic_self_verifier_prompt(context, current_answer_output)
                    logic_messages = self._build_messages(logic_prompt, visuals)
                    logic_output, _ = self._generate_once(
                        logic_messages,
                        sample_gen_kwargs,
                        max_new_tokens=max(1, self.logic_verifier_max_new_tokens),
                    )
                    round_record["self_verifier_feedback_raw"] = logic_output
                    logic_feedback, logic_parse_valid = self._parse_logic_step_edits_optional(
                        logic_output, current_answer_output
                    )
                    round_record["self_verifier_feedback_parse_valid"] = bool(logic_parse_valid)
                    round_record["self_verifier_feedback_parsed"] = logic_feedback
                    fallback_used = False
                    if (not logic_parse_valid) or (not str(logic_feedback or "").strip()):
                        logic_feedback = "No valid self-verifier feedback was produced. Re-emit the current answer unchanged."
                        fallback_used = True
                    round_record["self_verifier_feedback_fallback_used"] = fallback_used

                    rewrite_prompt = self._build_answer_rewrite_prompt(context, current_answer_output, logic_feedback)
                    rewrite_messages = self._build_messages(rewrite_prompt, visuals)
                    current_answer_output, _ = self._generate_once(
                        rewrite_messages,
                        sample_gen_kwargs,
                        stop_sequences=["</answer>"],
                        max_new_tokens=max(1, self.generation_chunk_max_new_tokens),
                    )
                    round_record["answer_after_rewrite"] = current_answer_output
                    logic_round_records.append(round_record)

                generation_metadata["performed_logic_verifier_rounds"] = len(logic_round_records)
                generation_metadata["final_answer_output"] = current_answer_output

                res.append(current_answer_output)
                all_generation_metadata.append(generation_metadata)
                self.cache_hook.add_partial("generate_until", (context, sample_gen_kwargs), current_answer_output)
                pbar.update(1)
                self._cleanup_after_sample()

        res = re_ords.get_original(res)
        self.last_generation_metadata = re_ords.get_original(all_generation_metadata)
        pbar.close()
        return res
