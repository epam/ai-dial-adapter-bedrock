import httpx
import pytest

from aidial_adapter_bedrock.deployments import ChatCompletionDeployment as D
from tests.utils.validation import check_enum_completeness

test_cases: list[tuple[D, bool, bool, bool]] = [
    (D.AMAZON_NOVA_PRO, True, True, True),
    (D.AMAZON_NOVA_LITE, True, True, True),
    (D.AMAZON_NOVA_MICRO, True, True, True),
    (D.MINIMAX_M25, True, True, True),
    (D.AI21_JAMBA_1_5_LARGE_V1, True, True, True),
    (D.AI21_JAMBA_1_5_MINI_V1, True, True, True),
    (D.ANTHROPIC_CLAUDE_V3_SONNET, True, True, True),
    (D.ANTHROPIC_CLAUDE_V3_5_SONNET, True, True, True),
    (D.ANTHROPIC_CLAUDE_V3_5_SONNET_V2, True, True, True),
    (D.ANTHROPIC_CLAUDE_V3_HAIKU, True, True, True),
    (D.ANTHROPIC_CLAUDE_V3_5_HAIKU, True, True, True),
    (D.ANTHROPIC_CLAUDE_V3_OPUS, True, True, True),
    (D.ANTHROPIC_CLAUDE_V3_7_SONNET, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_SONNET, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_OPUS, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_1_OPUS, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_6_OPUS, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_7_OPUS, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_8_OPUS, True, True, True),
    (D.ANTHROPIC_CLAUDE_V5_OPUS, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_5_HAIKU, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_5_HAIKU_MANTLE, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_5_SONNET, True, True, True),
    (D.ANTHROPIC_CLAUDE_V4_6_SONNET, True, True, True),
    (D.ANTHROPIC_CLAUDE_V5_SONNET, True, True, True),
    (D.ANTHROPIC_CLAUDE_V5_FABLE, True, True, True),
    (D.ANTHROPIC_CLAUDE_V5_1_FABLE, True, True, True),
    (D.ANTHROPIC_CLAUDE_V5_2_FABLE, True, True, True),
    (D.ANTHROPIC_CLAUDE_V5_5_HAIKU, True, True, True),
    (D.ANTHROPIC_CLAUDE_V5_5_OPUS, True, True, True),
    (D.ANTHROPIC_CLAUDE_V5_5_SONNET, True, True, True),
    (D.STABILITY_STABLE_DIFFUSION_3_5_LARGE_V1, False, True, True),
    (D.STABILITY_STABLE_IMAGE_ULTRA_V1, False, True, True),
    (D.STABILITY_STABLE_IMAGE_ULTRA_V1_1, False, True, True),
    (D.STABILITY_STABLE_IMAGE_CORE_V1_1, False, True, True),
    (D.META_LLAMA3_8B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA3_70B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA3_1_8B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA3_1_70B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA3_1_405B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA3_3_70B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA3_2_1B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA3_2_3B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA3_2_11B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA3_2_90B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA4_MAVERICK_17B_INSTRUCT_V1, True, True, True),
    (D.META_LLAMA4_SCOUT_17B_INSTRUCT_V1, True, True, True),
    (D.COHERE_COMMAND_R_V1, True, True, True),
    (D.COHERE_COMMAND_R_PLUS_V1, True, True, True),
    (D.DEEPSEEK_R1_V2, True, True, True),
    (D.DEEPSEEK_V3_2, True, True, True),
    (D.MINIMAX_M21, True, True, True),
    (D.MISTRAL_DEVSTRAL_2_123B, True, True, True),
    (D.MOONSHOTAI_KIMI_K2_5, True, True, True),
    (D.NVIDIA_NEMOTRON_NANO_9B_V2, True, True, True),
    (D.NVIDIA_NEMOTRON_NANO_12B_V2, True, True, True),
    (D.NVIDIA_NEMOTRON_NANO_3_30B, True, True, True),
    (D.NVIDIA_NEMOTRON_SUPER_3_120B, True, True, True),
    (D.OPENAI_GPT_OSS_20B, True, True, True),
    (D.OPENAI_GPT_OSS_120B, True, True, True),
    (D.OPENAI_GPT_OSS_SAFEGUARD_20B, True, True, True),
    (D.OPENAI_GPT_OSS_SAFEGUARD_120B, True, True, True),
    (D.ZAI_GLM_4_7, True, True, True),
    (D.ZAI_GLM_4_7_FLASH, True, True, True),
    (D.ZAI_GLM_5, True, True, True),
    (D.AMAZON_NOVA_2_LITE, True, True, True),
    (D.MISTRAL_MAGISTRAL_SMALL_2509, True, True, True),
    (D.MISTRAL_MINISTRAL_3_3B, True, True, True),
    (D.MISTRAL_MINISTRAL_3_8B, True, True, True),
    (D.MISTRAL_MINISTRAL_3_14B, True, True, True),
    (D.MISTRAL_LARGE_2402_V1, True, True, True),
    (D.MISTRAL_LARGE_3_675B, True, True, True),
    (D.MISTRAL_SMALL_2402_V1, True, True, True),
    (D.MISTRAL_PIXTRAL_LARGE_2502_V1, True, True, True),
    (D.MOONSHOTAI_KIMI_K3, True, True, True),
    (D.MOONSHOTAI_KIMI_K3_1, True, True, True),
    (D.QWEN_QWEN3_32B, True, True, True),
    (D.QWEN_QWEN3_235B_A22B_2507, True, True, True),
    (D.QWEN_QWEN3_CODER_NEXT, True, True, True),
    (D.QWEN_QWEN3_NEXT_80B_A3B, True, True, True),
    (D.QWEN_QWEN3_VL_235B_A22B, True, True, True),
    (D.WRITER_PALMYRA_VISION_7B, True, True, True),
    (D.XAI_GROK_4_6, True, True, True),
    (D.XAI_GROK_4_7, True, True, True),
]


check_enum_completeness([model for model, _, _, _ in test_cases])


async def assert_feature(
    http_client: httpx.AsyncClient,
    endpoint: str,
    is_supported: bool,
    headers: dict,
    payload: dict | None,
) -> None:
    if payload is None:
        response = await http_client.get(endpoint, headers=headers)
    else:
        response = await http_client.post(
            endpoint, json=payload, headers=headers
        )
    assert (response.status_code != 404) == is_supported, (
        f"is_supported={is_supported}, code={response.status_code}, url={endpoint}"
    )


@pytest.mark.parametrize(
    "deployment, tokenize_supported, truncate_supported, configuration_supported",
    test_cases,
)
async def test_model_features(
    test_http_client: httpx.AsyncClient,
    deployment: D,
    tokenize_supported: bool,
    truncate_supported: bool,
    configuration_supported: bool,
):
    headers = {"Content-Type": "application/json", "Api-Key": "dummy"}

    base = f"openai/deployments/{deployment.value}"

    tokenize_endpoint = f"{base}/tokenize"
    await assert_feature(
        test_http_client,
        tokenize_endpoint,
        tokenize_supported,
        headers,
        {
            "inputs": [
                {"type": "string", "value": "test"},
                {
                    "type": "request",
                    "value": {
                        "messages": [{"role": "user", "content": "test"}]
                    },
                },
            ]
        },
    )

    truncate_endpoint = f"{base}/truncate_prompt"
    await assert_feature(
        test_http_client,
        truncate_endpoint,
        truncate_supported,
        headers,
        {"inputs": [{"messages": [{"role": "user", "content": "test"}]}]},
    )

    configuration_endpoint = f"{base}/configuration"
    await assert_feature(
        test_http_client,
        configuration_endpoint,
        configuration_supported,
        headers,
        None,
    )
