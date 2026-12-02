"""Drop-in for the pre-0.7 ``lerobot.transport.services_pb2_grpc`` (AsyncInference subset)."""

from .async_inference_pb2_grpc import (  # noqa: F401
    AsyncInference,
    AsyncInferenceServicer,
    AsyncInferenceStub,
    add_AsyncInferenceServicer_to_server,
)
