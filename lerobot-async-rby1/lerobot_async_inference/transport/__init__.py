"""gRPC transport for the RB-Y1 async inference client/server.

lerobot 0.7.0 dropped the ``AsyncInference`` service from
``lerobot.transport``; ``async_inference.proto`` restores it on top of
lerobot's own ``services.proto`` (``Empty`` / ``TransferState``).
``services_pb2`` / ``services_pb2_grpc`` mirror the old lerobot module names.
"""

from . import services_pb2, services_pb2_grpc  # noqa: F401
