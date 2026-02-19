// ── Reasoning Steps ─────────────────────────────────────

export interface ReasoningStep {
  id: string;
  /** Step number in the sequence */
  index: number;
  /** The type of step */
  type: StepType;
  /** The content/output of this step */
  content: string;
  /** Confidence score (0-1) for this step */
  confidence: number;
  /** Tool calls made during this step */
  toolCalls?: ToolCall[];
  /** Tool results received */
  toolResults?: ToolResult[];
  /** Duration in milliseconds */
  durationMs: number;
  /** Token usage for this step */
  tokens?: { prompt: number; completion: number };
  /** Timestamp */
  timestamp: string;
  /** Metadata */
  metadata: Record<string, unknown>;
}

export type StepType =
  | "thought"       // reasoning/thinking step
  | "action"        // tool call / code execution
  | "observation"   // result of an action
  | "reflection"    // self-evaluation of progress
  | "plan"          // planning step
  | "revision"      // revising a previous thought
  | "answer"        // final answer
  | "error";        // error during execution

// ── Tool Calling ────────────────────────────────────────

export interface ToolCall {
  name: string;
  arguments: Record<string, unknown>;
}

export interface ToolResult {
  name: string;
  content: string;
  success: boolean;
  error?: string;
}

export interface ToolDef {
  name: string;
  description: string;
  parameters: Record<string, unknown>;
}

export type ToolHandler = (args: Record<string, unknown>) => Promise<string>;

// ── Reasoning Strategies ────────────────────────────────

export type StrategyType = "react" | "cot" | "tot" | "reflexion";

export interface ReasoningConfig {
  /** Strategy to use */
  strategy: StrategyType;
  /** Maximum reasoning steps before forcing an answer */
  maxSteps: number;
  /** Temperature for LLM calls (lower = more deterministic) */
  temperature?: number;
  /** Enable self-reflection after each step */
  reflection?: boolean;
  /** Enable planning (periodic plan revision) */
  planning?: boolean;
  /** Plan revision interval (every N steps) */
  planInterval?: number;
  /** Minimum confidence to accept an answer */
  minConfidence?: number;
  /** Enable verbose step logging */
  verbose?: boolean;
  /** Callbacks for step events */
  hooks?: ReasoningHooks;
}

export interface ReasoningHooks {
  onStep?: (step: ReasoningStep) => void | Promise<void>;
  onThought?: (thought: string) => void | Promise<void>;
  onAction?: (tool: string, args: Record<string, unknown>) => void | Promise<void>;
  onObservation?: (result: string) => void | Promise<void>;
  onReflection?: (reflection: string) => void | Promise<void>;
  onPlan?: (plan: string) => void | Promise<void>;
  onAnswer?: (answer: string) => void | Promise<void>;
  onError?: (error: Error) => void | Promise<void>;
}

// ── Reasoning Result ────────────────────────────────────

export interface ReasoningResult {
  /** Final answer */
  answer: string;
  /** All reasoning steps taken */
  steps: ReasoningStep[];
  /** Strategy used */
  strategy: StrategyType;
  /** Total duration in milliseconds */
  durationMs: number;
  /** Total token usage */
  tokens: { prompt: number; completion: number; total: number };
  /** Number of LLM calls made */
  llmCalls: number;
  /** Number of tool calls made */
  toolCalls: number;
  /** Whether the reasoning was successful */
  success: boolean;
  /** Error message if unsuccessful */
  error?: string;
}

// ── Tree-of-Thought Specific ────────────────────────────

export interface ThoughtBranch {
  id: string;
  parentId?: string;
  thought: string;
  score: number;
  depth: number;
  children: ThoughtBranch[];
  isTerminal: boolean;
  answer?: string;
}

export interface ToTConfig extends ReasoningConfig {
  strategy: "tot";
  /** Number of branches to explore at each step */
  branchFactor: number;
  /** Maximum tree depth */
  maxDepth: number;
  /** Beam width (top-k branches to keep) */
  beamWidth: number;
  /** Scoring method for branches */
  scoringMethod: "llm" | "heuristic";
}

// ── LLM Backend ─────────────────────────────────────────

export interface LLMBackend {
  name: string;
  /** Generate a completion */
  complete(messages: ChatMessage[], options?: CompletionOptions): Promise<LLMResponse>;
}

export interface ChatMessage {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  name?: string;
  tool_calls?: Array<{
    id: string;
    type: "function";
    function: { name: string; arguments: string };
  }>;
  tool_call_id?: string;
}

export interface CompletionOptions {
  temperature?: number;
  maxTokens?: number;
  stop?: string[];
  tools?: ToolDef[];
}

export interface LLMResponse {
  content: string;
  toolCalls?: ToolCall[];
  tokens?: { prompt: number; completion: number };
  finishReason?: "stop" | "tool_calls" | "length";
}

// ── Strategy Interface ──────────────────────────────────

export interface ReasoningStrategy {
  name: StrategyType;
  /** Execute reasoning on a task */
  reason(
    task: string,
    systemPrompt: string,
    tools: Map<string, { def: ToolDef; handler: ToolHandler }>,
    config: ReasoningConfig,
    backend: LLMBackend
  ): Promise<ReasoningResult>;
}
