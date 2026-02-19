import { ReActStrategy } from "./strategies/react.js";
import { ChainOfThoughtStrategy } from "./strategies/cot.js";
import { TreeOfThoughtStrategy } from "./strategies/tot.js";
import type {
  ReasoningConfig,
  ReasoningResult,
  ReasoningStrategy,
  StrategyType,
  ToolDef,
  ToolHandler,
  LLMBackend,
  ReasoningHooks,
  ToTConfig,
} from "./types.js";

const DEFAULT_CONFIG: ReasoningConfig = {
  strategy: "react",
  maxSteps: 10,
  temperature: 0.3,
  reflection: false,
  planning: false,
  planInterval: 3,
  minConfidence: 0.5,
  verbose: false,
};

/**
 * ReasoningEngine — the main entry point for agent reasoning.
 *
 * Supports multiple strategies:
 * - ReAct: multi-step reason-act loop with tool calling
 * - CoT: chain-of-thought with optional self-reflection
 * - ToT: tree-of-thought with beam search and branch scoring
 *
 * Usage:
 * ```ts
 * const engine = new ReasoningEngine(backend, { strategy: "react", maxSteps: 10 });
 * engine.tool("search", { name: "search", description: "...", parameters: {} }, handler);
 * const result = await engine.reason("What is the capital of France?");
 * ```
 */
export class ReasoningEngine {
  private backend: LLMBackend;
  private config: ReasoningConfig;
  private tools: Map<string, { def: ToolDef; handler: ToolHandler }> = new Map();
  private strategies: Map<StrategyType, ReasoningStrategy> = new Map();
  private systemPrompt: string;

  constructor(
    backend: LLMBackend,
    config?: Partial<ReasoningConfig>,
    systemPrompt?: string
  ) {
    this.backend = backend;
    this.config = { ...DEFAULT_CONFIG, ...config };
    this.systemPrompt = systemPrompt ?? "You are a helpful reasoning agent.";

    // Register built-in strategies
    this.strategies.set("react", new ReActStrategy());
    this.strategies.set("cot", new ChainOfThoughtStrategy());
    this.strategies.set("tot", new TreeOfThoughtStrategy());
  }

  // ── Configuration ───────────────────────────────────

  /** Set the system prompt */
  setSystemPrompt(prompt: string): this {
    this.systemPrompt = prompt;
    return this;
  }

  /** Set the LLM backend */
  setBackend(backend: LLMBackend): this {
    this.backend = backend;
    return this;
  }

  /** Update configuration */
  configure(config: Partial<ReasoningConfig>): this {
    this.config = { ...this.config, ...config };
    return this;
  }

  /** Set event hooks */
  hooks(hooks: ReasoningHooks): this {
    this.config.hooks = hooks;
    return this;
  }

  // ── Tools ───────────────────────────────────────────

  /** Register a tool */
  tool(name: string, def: ToolDef, handler: ToolHandler): this {
    this.tools.set(name, { def, handler });
    return this;
  }

  /** Register multiple tools */
  addTools(toolMap: Record<string, { def: ToolDef; handler: ToolHandler }>): this {
    for (const [name, entry] of Object.entries(toolMap)) {
      this.tools.set(name, entry);
    }
    return this;
  }

  /** Remove a tool */
  removeTool(name: string): this {
    this.tools.delete(name);
    return this;
  }

  // ── Reasoning ───────────────────────────────────────

  /**
   * Run reasoning on a task.
   * Uses the configured strategy (ReAct, CoT, or ToT).
   */
  async reason(task: string, overrides?: Partial<ReasoningConfig>): Promise<ReasoningResult> {
    const config = { ...this.config, ...overrides };
    const strategy = this.strategies.get(config.strategy);

    if (!strategy) {
      throw new Error(`Unknown strategy: ${config.strategy}. Available: ${Array.from(this.strategies.keys()).join(", ")}`);
    }

    return strategy.reason(task, this.systemPrompt, this.tools, config, this.backend);
  }

  /**
   * Run ReAct reasoning (convenience method).
   */
  async react(task: string, overrides?: Partial<ReasoningConfig>): Promise<ReasoningResult> {
    return this.reason(task, { ...overrides, strategy: "react" });
  }

  /**
   * Run Chain-of-Thought reasoning (convenience method).
   */
  async chainOfThought(task: string, overrides?: Partial<ReasoningConfig>): Promise<ReasoningResult> {
    return this.reason(task, { ...overrides, strategy: "cot" });
  }

  /**
   * Run Tree-of-Thought reasoning (convenience method).
   */
  async treeOfThought(task: string, overrides?: Partial<ToTConfig>): Promise<ReasoningResult> {
    return this.reason(task, {
      ...overrides,
      strategy: "tot",
      branchFactor: overrides?.branchFactor ?? 3,
      maxDepth: overrides?.maxDepth ?? 4,
      beamWidth: overrides?.beamWidth ?? 2,
      scoringMethod: overrides?.scoringMethod ?? "llm",
    } as Partial<ReasoningConfig>);
  }

  // ── Custom Strategies ───────────────────────────────

  /** Register a custom reasoning strategy */
  registerStrategy(strategy: ReasoningStrategy): this {
    this.strategies.set(strategy.name, strategy);
    return this;
  }

  /** Get available strategy names */
  getStrategies(): StrategyType[] {
    return Array.from(this.strategies.keys());
  }
}
