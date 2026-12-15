import json
import os
import re
from typing import Protocol

import httpx
from pydantic import BaseModel, ValidationError

from ..logging import setup_logger
from .constants import Confidence
from .utils import Label, RawValue


class LlmLabel(BaseModel):
    """Structured answer the LLM must return for one value."""

    value: RawValue
    label: Label | None
    confidence: Confidence


class LlmClient(Protocol):
    """Any LLM backend: `model` is its name, reported in the evaluation."""

    model: str

    def assign_labels(self, values: list[RawValue], labels: list[Label]) -> list[LlmLabel]:
        """Return one `LlmLabel` per value, choosing each label from `labels`."""
        ...


class _Answer(BaseModel):
    label: Label | None
    confidence: Confidence


class CloudflareLlmClient(LlmClient):
    """`LlmClient` backed by the Cloudflare Workers AI REST API (remote, free daily allowance).

    Credentials are read from `CF_ACCOUNT_ID` and `CF_TOKEN` (loaded from `.env` by `main.py`).
    One request per value: the prompt lists the allowed labels and asks for a JSON answer.
    """

    def __init__(self, model: str, temperature: float = 0.2) -> None:
        account_id, token = os.getenv('CF_ACCOUNT_ID'), os.getenv('CF_TOKEN')
        if not account_id or not token:
            raise RuntimeError('CF_ACCOUNT_ID and CF_TOKEN must be set: put them in .env')
        self.model = model
        self.temperature = temperature
        self._url = f'https://api.cloudflare.com/client/v4/accounts/{account_id}/ai/run/{model}'
        self._headers = {'Authorization': f'Bearer {token}'}
        self._logger = setup_logger(__name__)

    def assign_labels(self, values: list[RawValue], labels: list[Label]) -> list[LlmLabel]:
        """Return one `LlmLabel` per value. An unparseable answer becomes `unsure` with no label."""
        system_prompt = (
            'You map a country name, written in any language, to one label from the list below. '
            'Answer ONLY with JSON: {"label": "<exact label from the list, or null>", '
            '"confidence": "sure" or "unsure"}. '
            'Use null if the value is not a country (for example a continent). '
            'Use "unsure" if you are not certain.\n'
            f'Labels: {", ".join(labels)}'
        )
        with httpx.Client(headers=self._headers, timeout=60) as http:
            return [self._label_one(http, value, system_prompt) for value in values]

    def _label_one(self, http: httpx.Client, value: RawValue, system_prompt: str) -> LlmLabel:
        response = http.post(self._url, json={
            'messages': [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': value},
            ],
            'max_tokens': 60,
            'temperature': self.temperature,
        })
        response.raise_for_status()
        result = response.json()['result']
        # Newer models answer in the OpenAI chat format, older ones in `response`,
        # which Cloudflare already parses into a dict when the answer is valid JSON.
        text = result.get('response') or result['choices'][0]['message']['content'] or ''
        if isinstance(text, dict):
            text = json.dumps(text)
        match = re.search(r'\{.*?\}', text, flags=re.DOTALL)
        try:
            if match is None:
                raise ValueError('no JSON object in the answer')
            answer = _Answer.model_validate_json(match.group())
        except (ValueError, ValidationError):
            self._logger.warning(f'{self.model}: unparseable answer for {value!r}: {text!r}')
            return LlmLabel(value=value, label=None, confidence=Confidence.UNSURE)
        return LlmLabel(value=value, label=answer.label, confidence=answer.confidence)
