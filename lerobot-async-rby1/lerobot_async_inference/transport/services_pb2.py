"""Drop-in for the pre-0.7 ``lerobot.transport.services_pb2`` (AsyncInference subset).

Exposes ``Empty`` and ``TransferState`` from lerobot's own services.proto and
``Observation`` / ``Actions`` / ``PolicySetup`` from ``async_inference.proto``,
so call sites only change their import line.
"""

from lerobot.transport.services_pb2 import Empty, TransferState  # noqa: F401

from .async_inference_pb2 import Actions, Observation, PolicySetup  # noqa: F401

TRANSFER_UNKNOWN = TransferState.TRANSFER_UNKNOWN
TRANSFER_BEGIN = TransferState.TRANSFER_BEGIN
TRANSFER_MIDDLE = TransferState.TRANSFER_MIDDLE
TRANSFER_END = TransferState.TRANSFER_END
