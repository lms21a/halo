"""Weight updates for the native LFM3 actor over Halo's typed c10d broadcast protocol."""

from halo.inference.lfm3_protocol import LFM3_PROTOCOL
from halo.weight_sync.clients.base import ServerFlags
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from halo.weight_sync.transport.bounded_waits import CHUNK_SYNC_TIMEOUT_S


class LFM3WeightSyncClient(SGLangWeightSyncClient):
    BACKEND_KEY = "lfm3"
    BACKEND_NAME = "native LFM3"
    ENGINE_RELEASE = "Halo native LFM3"
    GROUP_HOST_ENV = "HALO_LFM3_GROUP_HOST"
    SUPPORTED_MODEL_TYPES = frozenset({"lfm3"})
    UNSERVABLE_MODEL_TYPES = {}
    REQUIRED_PATCHES = {}
    MISSING_PATCH_EFFECTS = {}
    CHUNK_FAILURE_REMEDIES = {}
    CO_LOADED_PARAM_GROUPS = ()
    FIXED_LLAMA_4_SCALE_START = None
    REPORTS_INSTANCE_ID = True
    ADAPTER_SYNC_REFUSAL = "The native actor takes full BF16 weight updates. Use merged weights."
    ADAPTER_SERVABLE_MODULES = ()
    ADAPTER_DIRECTORY_LOAD_ROUTE = None
    ADAPTER_UNLOAD_ROUTE = None
    PAUSE_REQUEST = {"json": {"mode": "drain"}}
    PAUSE_TIMEOUT_S = CHUNK_SYNC_TIMEOUT_S
    IMAGE_REMEDY = "Start the native LFM3 server from the same Halo checkout as the trainer."
    CONTEXT_WINDOW_FLAG = "--max-model-len"
    CHAT_TEMPLATE_FLAG = "the LFM3 checkpoint's chat template"
    _INIT_LOG = "LFM3 NCCL init: actor ranks={engine_ws}, master={master}:{port}, listening on {bind}"
    _READY_LOG = "LFM3 NCCL weight transfer initialized"
    _FORMATION_FAILURE = "LFM3 actor {url} could not join the weight-update group at {master}:{port}. Check {env}."

    @classmethod
    def _flags_in(cls, info: dict) -> ServerFlags:
        return ServerFlags(
            toolkit_image=(
                info.get("protocol") == LFM3_PROTOCOL
                and info.get("model_type") == "lfm3"
                and info.get("weight_update_format") == "hf_floating_point"
            ),
            instance_id=info.get("instance_id"),
            pipeline_stages=1,
            captures_routing=False,
            dtype=info.get("dtype"),
            # The native loader packs the floating update after the full transaction arrives.
            quantization="",
            reasoning_parser=info.get("reasoning_parser", ""),
            tool_call_parser=info.get("tool_call_parser", ""),
            extras={"native_precision": info.get("native_precision"), "actor_options": info.get("graph_options")},
        )

    def _read_paused(self) -> bool:
        info = self._server_info()
        self._require_toolkit_image(self._flags_in(info))
        return info["paused"]
