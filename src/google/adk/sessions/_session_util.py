# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Utility functions for session service."""

from __future__ import annotations

import builtins
import pickle
from typing import Any
from typing import Optional
from typing import Type
from typing import TypeVar

from .state import State


class RestrictedUnpickler(pickle.Unpickler):
  """A restricted unpickler that only allows specific safe classes."""

  SAFE_BUILTINS = {
      "int",
      "float",
      "complex",
      "bool",
      "str",
      "bytes",
      "bytearray",
      "list",
      "tuple",
      "set",
      "frozenset",
      "dict",
      "NoneType",
  }

  def find_class(self, module, name):
    # Only allow safe builtins
    if module == "builtins" and name in self.SAFE_BUILTINS:
      return getattr(builtins, name)

    # Allow datetime classes
    if module == "datetime":
      import datetime

      return getattr(datetime, name)

    # Allow uuid classes
    if module == "_uuid" or module == "uuid":
      import uuid

      return getattr(uuid, name)

    # Allow google.adk classes
    if module.startswith("google.adk."):
      return super().find_class(module, name)

    # Allow google.genai classes
    if module.startswith("google.genai."):
      return super().find_class(module, name)

    # Allow pydantic classes (needed for EventActions which is a BaseModel)
    if module.startswith("pydantic") or module.startswith("pydantic_core"):
      return super().find_class(module, name)

    # Allow collections
    if module == "collections":
      return super().find_class(module, name)

    # Forbid everything else
    raise pickle.UnpicklingError(f"global '{module}.{name}' is forbidden")

M = TypeVar("M")


def decode_model(
    data: Optional[dict[str, Any]], model_cls: Type[M]
) -> Optional[M]:
  """Decodes a pydantic model object from a JSON dictionary."""
  if data is None:
    return None
  return model_cls.model_validate(data)


def extract_state_delta(
    state: dict[str, Any],
) -> dict[str, dict[str, Any]]:
  """Extracts app, user, and session state deltas from a state dictionary."""
  deltas = {"app": {}, "user": {}, "session": {}}
  if state:
    for key in state.keys():
      if key.startswith(State.APP_PREFIX):
        deltas["app"][key.removeprefix(State.APP_PREFIX)] = state[key]
      elif key.startswith(State.USER_PREFIX):
        deltas["user"][key.removeprefix(State.USER_PREFIX)] = state[key]
      elif not key.startswith(State.TEMP_PREFIX):
        deltas["session"][key] = state[key]
  return deltas
