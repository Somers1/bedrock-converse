from .converse import (
    Converse, ConverseAgent, StructuredConverse, StructuredMaverick,
    Message, Prompt, ConverseResponse, ConverseInferenceConfig,
    ThinkingConfig, SystemContent, MessageContent, Document, Image, Video, VideoSource, S3Location,
    ToolUse, ToolResult, ToolResultContent, Tool, ToolSpec, ToolChoice,
    ConverseToolConfig, AdditionalModelRequestFields, ConversePerformanceConfig,
    Finish, structured_model_factory, TokenUsage
)
from .tools import tool, Tools, exit_tool, ModelSwitch, model_switch
from .media import MediaBudget
from .embedding import (
    BedrockEmbedding, OpenAIEmbedding, MantleEmbedding,
    MultimodalInput, EmbeddingResponse, TextChunker, S3VectorsStore,
    VectorItem, VectorResponse
)
from .bases import BaseCallbackHandler
from .cassette import Cassette
from .callbacks import PrintCallback

try:
    from .mantle import Mantle, MantleAgent, StructuredMantle
except ImportError as exc:
    if getattr(exc, "name", None) != "openai":
        raise
    Mantle = None
    MantleAgent = None
    StructuredMantle = None

try:
    from .gemini import Gemini, GeminiAgent, StructuredGemini
except ImportError as exc:
    if getattr(exc, "name", None) != "openai":
        raise
    Gemini = None
    GeminiAgent = None
    StructuredGemini = None
