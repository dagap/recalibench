"""Jev (TypeSafe, hosted). Vendor specifics only; the wire format is in systemone.py.

Source: https://docs.typesafe.ai (api/system-one, api/errors, models), checked 2026-11-22.

Only input tokens are billed. 429 and 529 are retried by ApiModel; other 4xx are
fatal. Several questions may share one request (ApiModel's batch_questions /
batch_repeats; docs: cookbooks/parallel_questions). Measured live 2026-11-22: each
request bills ~270 tokens of overhead plus the state once, so batching 3 questions
bills 2.5x fewer tokens (binary) or 1.5x (choice, whose option text is billed per
question). Batched answers match separate ones (mean diff 0.004), and batched repeats
vary as much as separate ones. Probabilities come back rounded to 2 decimals.
"""

import json
import os
from typing import Any

from recalibench.models.base_api import FatalApiError
from recalibench.models.systemone import SystemOneModel

CHARS_PER_TOKEN = 3  # conservative: TypeSafe's tokenizer is not documented
# Billed per request on top of state + questions. Live smoke run, 2026-11-22, 61 calls
# over 3 tasks: input_tokens ~= 270 + chars / 3.9 (max error 8%). 300 + chars / 3
# never undercounted there.
REQUEST_OVERHEAD_TOKENS = 300


class JevModel(SystemOneModel):
    def headers(self) -> dict[str, str]:
        key = os.environ.get(self.api_key_env, "")
        if not key:
            raise FatalApiError(
                f"{self.model_id}: set {self.api_key_env} (e.g. in .env) for live runs"
            )
        return {"Authorization": f"Bearer {key}"}

    def count_tokens(self, request: dict[str, Any]) -> int:
        chars = len(json.dumps(request["state"], ensure_ascii=False)) + len(
            json.dumps(request["questions"], ensure_ascii=False)
        )
        return REQUEST_OVERHEAD_TOKENS + chars // CHARS_PER_TOKEN + 1
