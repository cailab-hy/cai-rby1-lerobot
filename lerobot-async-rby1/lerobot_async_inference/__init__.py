# Copyright 2024 The HuggingFace Inc. team. All rights reserved.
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

"""
Async inference server/client (gRPC / GR00T-ZMQ / Pi0.5-ZMQ) for RB-Y1.

lerobot 0.7.0 removed the ``AsyncInference`` gRPC service this package is
built on; it is vendored in ``lerobot_async_inference.transport`` (same wire
protocol as lerobot <= 0.6.x), so the package runs on lerobot 0.7.x.
Install with ``pip install -e lerobot-async-rby1``.

Available modules (import directly)::

    from lerobot_async_inference.policy_server import ...
    from lerobot_async_inference.robot_client import ...
"""

__all__: list[str] = []
