// ── Core ────────────────────────────────────────────────
export { ReasoningEngine } from "./engine.js";

// ── Strategies ──────────────────────────────────────────
export { ReActStrategy } from "./strategies/react.js";
export { ChainOfThoughtStrategy } from "./strategies/cot.js";
export { TreeOfThoughtStrategy } from "./strategies/tot.js";

// ── Backends ────────────────────────────────────────────
export {
  OpenAIBackend,
  openaiBackend,
  veniceBackend,
  groqBackend,
  ollamaBackend,
  agentsEcoBackend,
} from "./backends/openai.js";

export {
  HuggingFaceBackend,
  hfInferenceBackend,
  hfEndpointBackend,
  tgiBackend,
  SMOLAGENTS_MODELS,
} from "./backends/huggingface.js";

// ── Types ───────────────────────────────────────────────
export type {
  // Steps
  ReasoningStep,
  StepType,
  // Tools
  ToolCall,
  ToolResult,
  ToolDef,
  ToolHandler,
  // Config
  ReasoningConfig,
  ReasoningHooks,
  StrategyType,
  // Results
  ReasoningResult,
  // Tree-of-Thought
  ThoughtBranch,
  ToTConfig,
  // LLM
  LLMBackend,
  ChatMessage,
  CompletionOptions,
  LLMResponse,
  // Strategy interface
  ReasoningStrategy,
} from "./types.js";
