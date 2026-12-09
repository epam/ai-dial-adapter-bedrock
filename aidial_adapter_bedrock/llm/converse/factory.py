from collections.abc import Awaitable, Callable
from enum import Enum
from typing import assert_never

from aidial_adapter_anthropic.adapter import ChatCompletionAdapter
from pydantic import BaseModel

from aidial_adapter_bedrock.bedrock import Bedrock
from aidial_adapter_bedrock.deployments import ChatCompletionDeployment as CCD
from aidial_adapter_bedrock.dial_api.storage import create_file_storage
from aidial_adapter_bedrock.llm.chat_model import default_preprocess_messages
from aidial_adapter_bedrock.llm.converse.adapter import ConverseAdapter
from aidial_adapter_bedrock.llm.converse.tokenizers import (
    default_converse_tokenizer_factory,
    upstream_converse_tokenizer_factory,
)
from aidial_adapter_bedrock.llm.converse.types import (
    ConverseDeployment,
    ConverseDocumentType,
    ConverseImageType,
    ConverseMessages,
    ConverseRequestWrapper,
)
from aidial_adapter_bedrock.llm.decorator.base import compose_decorators
from aidial_adapter_bedrock.llm.decorator.caching import caching_decorator
from aidial_adapter_bedrock.llm.decorator.preprocess_messages import (
    preprocess_messages_decorator,
)
from aidial_adapter_bedrock.llm.decorator.replicator import replicator_decorator
from aidial_adapter_bedrock.llm.model.llama.v3 import (
    ConverseAdapterWithStreamingEmulation,
)
from aidial_adapter_bedrock.utils.adapter_deployments import (
    AdapterChatCompletionDeployment,
)


class ToolsSupport(Enum):
    NONE = 0
    NON_STREAMING_ONLY = 1
    ALWAYS = 2


_TOKENIZER_FACTORY = Callable[
    [ConverseDeployment, Bedrock, ConverseRequestWrapper],
    Callable[[ConverseMessages], Awaitable[int]],
]


def _get_tokenizer_factory(
    deployment: CCD,
) -> _TOKENIZER_FACTORY:
    match deployment:
        case (
            CCD.AMAZON_NOVA_PRO
            | CCD.AMAZON_NOVA_LITE
            | CCD.AMAZON_NOVA_MICRO
            | CCD.AMAZON_NOVA_2_LITE
            | CCD.AI21_JAMBA_1_5_LARGE_V1
            | CCD.AI21_JAMBA_1_5_MINI_V1
            | CCD.ANTHROPIC_CLAUDE_V3_SONNET
            | CCD.ANTHROPIC_CLAUDE_V3_5_SONNET
            | CCD.ANTHROPIC_CLAUDE_V3_5_SONNET_V2
            | CCD.ANTHROPIC_CLAUDE_V3_HAIKU
            | CCD.ANTHROPIC_CLAUDE_V3_5_HAIKU
            | CCD.ANTHROPIC_CLAUDE_V3_OPUS
            | CCD.ANTHROPIC_CLAUDE_V3_7_SONNET
            | CCD.ANTHROPIC_CLAUDE_V4_OPUS
            | CCD.ANTHROPIC_CLAUDE_V4_5_HAIKU_MANTLE
            | CCD.ANTHROPIC_CLAUDE_V4_7_OPUS
            | CCD.ANTHROPIC_CLAUDE_V4_8_OPUS
            | CCD.ANTHROPIC_CLAUDE_V5_SONNET
            | CCD.ANTHROPIC_CLAUDE_V5_OPUS
            | CCD.META_LLAMA3_8B_INSTRUCT_V1
            | CCD.META_LLAMA3_70B_INSTRUCT_V1
            | CCD.META_LLAMA3_1_8B_INSTRUCT_V1
            | CCD.META_LLAMA3_1_70B_INSTRUCT_V1
            | CCD.META_LLAMA3_1_405B_INSTRUCT_V1
            | CCD.META_LLAMA3_2_1B_INSTRUCT_V1
            | CCD.META_LLAMA3_2_3B_INSTRUCT_V1
            | CCD.META_LLAMA3_2_11B_INSTRUCT_V1
            | CCD.META_LLAMA3_2_90B_INSTRUCT_V1
            | CCD.META_LLAMA3_3_70B_INSTRUCT_V1
            | CCD.META_LLAMA4_MAVERICK_17B_INSTRUCT_V1
            | CCD.META_LLAMA4_SCOUT_17B_INSTRUCT_V1
            | CCD.COHERE_COMMAND_R_V1
            | CCD.COHERE_COMMAND_R_PLUS_V1
            | CCD.ANTHROPIC_CLAUDE_V5_5_HAIKU
            | CCD.ANTHROPIC_CLAUDE_V5_5_OPUS
            | CCD.ANTHROPIC_CLAUDE_V5_5_SONNET
            # Fable 5.1 and 5.2 reject the CountTokens API:
            # > The provided model doesn't support counting tokens.
            | CCD.ANTHROPIC_CLAUDE_V5_1_FABLE
            | CCD.ANTHROPIC_CLAUDE_V5_2_FABLE
            | CCD.DEEPSEEK_R1_V2
            | CCD.DEEPSEEK_V3_2
            | CCD.MINIMAX_M21
            | CCD.MINIMAX_M25
            | CCD.MISTRAL_DEVSTRAL_2_123B
            | CCD.MISTRAL_MAGISTRAL_SMALL_2509
            | CCD.MISTRAL_MINISTRAL_3_3B
            | CCD.MISTRAL_MINISTRAL_3_8B
            | CCD.MISTRAL_MINISTRAL_3_14B
            | CCD.MISTRAL_LARGE_2402_V1
            | CCD.MISTRAL_LARGE_3_675B
            | CCD.MISTRAL_SMALL_2402_V1
            | CCD.MISTRAL_PIXTRAL_LARGE_2502_V1
            | CCD.MOONSHOTAI_KIMI_K2_5
            | CCD.MOONSHOTAI_KIMI_K3
            | CCD.MOONSHOTAI_KIMI_K3_1
            | CCD.NVIDIA_NEMOTRON_NANO_9B_V2
            | CCD.NVIDIA_NEMOTRON_NANO_12B_V2
            | CCD.NVIDIA_NEMOTRON_NANO_3_30B
            | CCD.NVIDIA_NEMOTRON_SUPER_3_120B
            | CCD.OPENAI_GPT_OSS_20B
            | CCD.OPENAI_GPT_OSS_120B
            | CCD.OPENAI_GPT_OSS_SAFEGUARD_20B
            | CCD.OPENAI_GPT_OSS_SAFEGUARD_120B
            | CCD.QWEN_QWEN3_32B
            | CCD.QWEN_QWEN3_235B_A22B_2507
            | CCD.QWEN_QWEN3_CODER_NEXT
            | CCD.QWEN_QWEN3_NEXT_80B_A3B
            | CCD.QWEN_QWEN3_VL_235B_A22B
            | CCD.WRITER_PALMYRA_VISION_7B
            | CCD.XAI_GROK_4_6
            | CCD.XAI_GROK_4_7
            | CCD.ZAI_GLM_4_7
            | CCD.ZAI_GLM_4_7_FLASH
            | CCD.ZAI_GLM_5
        ):
            return default_converse_tokenizer_factory
        case (
            CCD.ANTHROPIC_CLAUDE_V4_5_HAIKU
            | CCD.ANTHROPIC_CLAUDE_V4_SONNET
            | CCD.ANTHROPIC_CLAUDE_V4_5_SONNET
            | CCD.ANTHROPIC_CLAUDE_V4_6_OPUS
            | CCD.ANTHROPIC_CLAUDE_V4_6_SONNET
            | CCD.ANTHROPIC_CLAUDE_V4_1_OPUS
            | CCD.ANTHROPIC_CLAUDE_V5_FABLE
        ):
            return upstream_converse_tokenizer_factory
        case (
            CCD.STABILITY_STABLE_DIFFUSION_3_5_LARGE_V1
            | CCD.STABILITY_STABLE_IMAGE_CORE_V1_1
            | CCD.STABILITY_STABLE_IMAGE_ULTRA_V1
            | CCD.STABILITY_STABLE_IMAGE_ULTRA_V1_1
        ):
            raise ValueError(
                "Stability AI deployments are not supported by Converse API adapter."
            )
        case _:
            assert_never(deployment)


class ConverseAdapterFactory(BaseModel):
    deployment: AdapterChatCompletionDeployment
    get_client: Callable[[], Awaitable[Bedrock]]
    api_key: str

    async def create(
        self,
        *,
        tools_support: ToolsSupport = ToolsSupport.NONE,
        supported_image_types: list[ConverseImageType] | None = None,
        supported_document_types: list[ConverseDocumentType] | None = None,
        ensure_non_empty_tool_descriptions: bool = False,
    ) -> ChatCompletionAdapter:
        cls = (
            ConverseAdapterWithStreamingEmulation
            if tools_support == ToolsSupport.NON_STREAMING_ONLY
            else ConverseAdapter
        )

        model = cls(
            deployment=self.deployment.upstream_deployment_id,
            bedrock=await self.get_client(),
            storage=create_file_storage(self.api_key),
            input_tokenizer_factory=_get_tokenizer_factory(
                self.deployment.reference_deployment_id
            ),
            support_tools=tools_support != ToolsSupport.NONE,
            supported_image_types=supported_image_types or [],
            supported_document_types=supported_document_types or [],
            ensure_non_empty_tool_descriptions=ensure_non_empty_tool_descriptions,
        )
        return compose_decorators(
            preprocess_messages_decorator(default_preprocess_messages),
            replicator_decorator(),
            caching_decorator(),
        )(model)
