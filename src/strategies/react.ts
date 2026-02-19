import { randomUUID } from "node:crypto";
import type {
  ReasoningStrategy,
  ReasoningConfig,
  ReasoningResult,
  ReasoningStep,
  ToolDef,
  ToolHandler,
  ToolCall,
  LLMBackend,
  ChatMessage,
} from "../types.js";

const REACT_SYSTEM_SUFFIX = `

You are a reasoning agent that solves tasks step by step using the ReAct framework.

For each step, you MUST follow this format exactly:

Thought: <your reasoning about what to do next>
Action: <tool_name>
Action Input: <JSON arguments for the tool>

After receiving an observation, continue reasoning.

When you have enough information to answer, respond with:

Thought: <final reasoning>
Answer: <your final answer>

Rules:
- Always think before acting.
- Use tools when you need external information or computation.
- If a tool call fails, reflect on why and try a different approach.
- Be concise but thorough in your reasoning.
- If you are unsure, state your uncertainty.
`;

const REFLECTION_PROMPT = `
Reflect on your progress so far. Consider:
1. What have you learned from the steps taken?
2. Are you on the right track to solve the task?
3. What should you do differently?
4. How confident are you in your current approach?

Provide a brief reflection.
`;

const PLAN_PROMPT = `
Based on the task and your progress so far, create or revise your plan.
List the remaining steps needed to solve the task.
Be specific and actionable.
`;

/**
 * ReAct (Reason + Act) strategy.
 *
 * Implements the multi-step reasoning loop from SmolAgents / Yao et al. 2022.
 * Each step: Thought -> Action -> Observation, with optional reflection and planning.
 */
export class ReActStrategy implements ReasoningStrategy {
  readonly name = "react" as const;

  async reason(
    task: string,
    systemPrompt: string,
    tools: Map<string, { def: ToolDef; handler: ToolHandler }>,
    config: ReasoningConfig,
    backend: LLMBackend
  ): Promise<ReasoningResult> {
    const startTime = Date.now();
    const steps: ReasoningStep[] = [];
    let totalPromptTokens = 0;
    let totalCompletionTokens = 0;
    let llmCalls = 0;
    let toolCallCount = 0;

    // Build system message
    const fullSystemPrompt = systemPrompt + REACT_SYSTEM_SUFFIX + this.buildToolDescriptions(tools);
    const messages: ChatMessage[] = [
      { role: "system", content: fullSystemPrompt },
      { role: "user", content: task },
    ];

    // Optional initial planning step
    if (config.planning) {
      const planStep = await this.planStep(messages, backend, config, steps.length);
      if (planStep) {
        steps.push(planStep);
        messages.push({ role: "assistant", content: `Plan: ${planStep.content}` });
        totalPromptTokens += planStep.tokens?.prompt ?? 0;
        totalCompletionTokens += planStep.tokens?.completion ?? 0;
        llmCalls++;
        await config.hooks?.onPlan?.(planStep.content);
        await config.hooks?.onStep?.(planStep);
      }
    }

    // ReAct loop
    for (let i = 0; i < config.maxSteps; i++) {
      const stepStart = Date.now();

      // Get LLM completion
      let response;
      try {
        response = await backend.complete(messages, {
          temperature: config.temperature ?? 0.3,
          maxTokens: 2048,
        });
      } catch (err) {
        const errorStep = this.makeStep(steps.length, "error", `LLM call failed: ${err}`, 0, stepStart);
        steps.push(errorStep);
        await config.hooks?.onError?.(err instanceof Error ? err : new Error(String(err)));
        break;
      }

      llmCalls++;
      totalPromptTokens += response.tokens?.prompt ?? 0;
      totalCompletionTokens += response.tokens?.completion ?? 0;

      const parsed = this.parseResponse(response.content);

      // Handle final answer
      if (parsed.answer) {
        const answerStep = this.makeStep(steps.length, "answer", parsed.answer, 0.9, stepStart);
        if (parsed.thought) {
          const thoughtStep = this.makeStep(steps.length, "thought", parsed.thought, 0.7, stepStart);
          steps.push(thoughtStep);
          await config.hooks?.onThought?.(parsed.thought);
          await config.hooks?.onStep?.(thoughtStep);
        }
        steps.push(answerStep);
        messages.push({ role: "assistant", content: response.content });
        await config.hooks?.onAnswer?.(parsed.answer);
        await config.hooks?.onStep?.(answerStep);

        return this.buildResult(parsed.answer, steps, startTime, totalPromptTokens, totalCompletionTokens, llmCalls, toolCallCount, true);
      }

      // Handle thought
      if (parsed.thought) {
        const thoughtStep = this.makeStep(steps.length, "thought", parsed.thought, 0.7, stepStart);
        steps.push(thoughtStep);
        await config.hooks?.onThought?.(parsed.thought);
        await config.hooks?.onStep?.(thoughtStep);
        if (config.verbose) {
          console.log(`[Step ${steps.length}] Thought: ${parsed.thought}`);
        }
      }

      // Handle action (tool call)
      if (parsed.action && parsed.actionInput) {
        const actionStep = this.makeStep(
          steps.length, "action",
          `${parsed.action}(${JSON.stringify(parsed.actionInput)})`,
          0.7, stepStart,
          [{ name: parsed.action, arguments: parsed.actionInput }]
        );
        steps.push(actionStep);
        await config.hooks?.onAction?.(parsed.action, parsed.actionInput);
        await config.hooks?.onStep?.(actionStep);

        if (config.verbose) {
          console.log(`[Step ${steps.length}] Action: ${parsed.action}(${JSON.stringify(parsed.actionInput)})`);
        }

        // Execute tool
        const toolEntry = tools.get(parsed.action);
        let observation: string;
        let toolSuccess = true;

        if (!toolEntry) {
          observation = `Error: Tool '${parsed.action}' not found. Available tools: ${Array.from(tools.keys()).join(", ")}`;
          toolSuccess = false;
        } else {
          try {
            observation = await toolEntry.handler(parsed.actionInput);
            toolCallCount++;
          } catch (err) {
            observation = `Error executing tool '${parsed.action}': ${err}`;
            toolSuccess = false;
          }
        }

        // Record observation
        const obsStep = this.makeStep(steps.length, "observation", observation, toolSuccess ? 0.8 : 0.3, stepStart);
        obsStep.toolResults = [{ name: parsed.action, content: observation, success: toolSuccess }];
        steps.push(obsStep);
        await config.hooks?.onObservation?.(observation);
        await config.hooks?.onStep?.(obsStep);

        if (config.verbose) {
          console.log(`[Step ${steps.length}] Observation: ${observation.slice(0, 200)}`);
        }

        // Add to messages
        messages.push({ role: "assistant", content: response.content });
        messages.push({ role: "user", content: `Observation: ${observation}` });
      } else if (!parsed.answer) {
        // No action and no answer — LLM gave unstructured response
        messages.push({ role: "assistant", content: response.content });
        messages.push({
          role: "user",
          content: "Please follow the format: Thought/Action/Action Input or Thought/Answer.",
        });
      }

      // Optional reflection
      if (config.reflection && (i + 1) % 3 === 0) {
        const reflectionStep = await this.reflectStep(messages, backend, config, steps.length);
        if (reflectionStep) {
          steps.push(reflectionStep);
          messages.push({ role: "assistant", content: `Reflection: ${reflectionStep.content}` });
          totalPromptTokens += reflectionStep.tokens?.prompt ?? 0;
          totalCompletionTokens += reflectionStep.tokens?.completion ?? 0;
          llmCalls++;
          await config.hooks?.onReflection?.(reflectionStep.content);
          await config.hooks?.onStep?.(reflectionStep);
        }
      }

      // Optional plan revision
      if (config.planning && config.planInterval && (i + 1) % config.planInterval === 0) {
        const planStep = await this.planStep(messages, backend, config, steps.length);
        if (planStep) {
          steps.push(planStep);
          messages.push({ role: "assistant", content: `Revised Plan: ${planStep.content}` });
          totalPromptTokens += planStep.tokens?.prompt ?? 0;
          totalCompletionTokens += planStep.tokens?.completion ?? 0;
          llmCalls++;
          await config.hooks?.onPlan?.(planStep.content);
          await config.hooks?.onStep?.(planStep);
        }
      }
    }

    // Max steps reached — force a final answer
    messages.push({
      role: "user",
      content: "You have reached the maximum number of steps. Please provide your best answer now based on what you have learned.",
    });

    try {
      const finalResponse = await backend.complete(messages, { temperature: 0.2, maxTokens: 1024 });
      llmCalls++;
      totalPromptTokens += finalResponse.tokens?.prompt ?? 0;
      totalCompletionTokens += finalResponse.tokens?.completion ?? 0;

      const parsed = this.parseResponse(finalResponse.content);
      const answer = parsed.answer || finalResponse.content;
      const answerStep = this.makeStep(steps.length, "answer", answer, 0.5, Date.now());
      steps.push(answerStep);

      return this.buildResult(answer, steps, startTime, totalPromptTokens, totalCompletionTokens, llmCalls, toolCallCount, true);
    } catch {
      return this.buildResult(
        "Failed to produce a final answer within the step limit.",
        steps, startTime, totalPromptTokens, totalCompletionTokens, llmCalls, toolCallCount, false
      );
    }
  }

  // ── Helpers ─────────────────────────────────────────

  private parseResponse(content: string): {
    thought?: string;
    action?: string;
    actionInput?: Record<string, unknown>;
    answer?: string;
  } {
    const result: {
      thought?: string;
      action?: string;
      actionInput?: Record<string, unknown>;
      answer?: string;
    } = {};

    // Extract Thought
    const thoughtMatch = content.match(/Thought:\s*([\s\S]*?)(?=\n(?:Action|Answer):|$)/i);
    if (thoughtMatch) result.thought = thoughtMatch[1].trim();

    // Extract Answer
    const answerMatch = content.match(/Answer:\s*([\s\S]*?)$/i);
    if (answerMatch) {
      result.answer = answerMatch[1].trim();
      return result;
    }

    // Extract Action
    const actionMatch = content.match(/Action:\s*(\S+)/i);
    if (actionMatch) result.action = actionMatch[1].trim();

    // Extract Action Input
    const inputMatch = content.match(/Action Input:\s*([\s\S]*?)(?=\n(?:Thought|Action|Answer):|$)/i);
    if (inputMatch) {
      try {
        result.actionInput = JSON.parse(inputMatch[1].trim());
      } catch {
        // Try to parse as key-value if not valid JSON
        result.actionInput = { input: inputMatch[1].trim() };
      }
    }

    return result;
  }

  private buildToolDescriptions(tools: Map<string, { def: ToolDef; handler: ToolHandler }>): string {
    if (tools.size === 0) return "\n\nYou have no tools available. Reason through the problem using your knowledge.";

    const lines = ["\n\nAvailable tools:"];
    for (const [name, { def }] of tools) {
      lines.push(`- ${name}: ${def.description}`);
      if (def.parameters && Object.keys(def.parameters).length > 0) {
        lines.push(`  Parameters: ${JSON.stringify(def.parameters)}`);
      }
    }
    return lines.join("\n");
  }

  private async reflectStep(
    messages: ChatMessage[],
    backend: LLMBackend,
    config: ReasoningConfig,
    index: number
  ): Promise<ReasoningStep | null> {
    const start = Date.now();
    try {
      const reflectionMessages: ChatMessage[] = [
        ...messages,
        { role: "user", content: REFLECTION_PROMPT },
      ];
      const response = await backend.complete(reflectionMessages, { temperature: 0.4, maxTokens: 512 });
      return {
        id: randomUUID(),
        index,
        type: "reflection",
        content: response.content,
        confidence: 0.6,
        durationMs: Date.now() - start,
        tokens: response.tokens,
        timestamp: new Date().toISOString(),
        metadata: {},
      };
    } catch {
      return null;
    }
  }

  private async planStep(
    messages: ChatMessage[],
    backend: LLMBackend,
    config: ReasoningConfig,
    index: number
  ): Promise<ReasoningStep | null> {
    const start = Date.now();
    try {
      const planMessages: ChatMessage[] = [
        ...messages,
        { role: "user", content: PLAN_PROMPT },
      ];
      const response = await backend.complete(planMessages, { temperature: 0.3, maxTokens: 512 });
      return {
        id: randomUUID(),
        index,
        type: "plan",
        content: response.content,
        confidence: 0.7,
        durationMs: Date.now() - start,
        tokens: response.tokens,
        timestamp: new Date().toISOString(),
        metadata: {},
      };
    } catch {
      return null;
    }
  }

  private makeStep(
    index: number,
    type: ReasoningStep["type"],
    content: string,
    confidence: number,
    startTime: number,
    toolCalls?: ToolCall[]
  ): ReasoningStep {
    return {
      id: randomUUID(),
      index,
      type,
      content,
      confidence,
      toolCalls,
      durationMs: Date.now() - startTime,
      timestamp: new Date().toISOString(),
      metadata: {},
    };
  }

  private buildResult(
    answer: string,
    steps: ReasoningStep[],
    startTime: number,
    promptTokens: number,
    completionTokens: number,
    llmCalls: number,
    toolCalls: number,
    success: boolean
  ): ReasoningResult {
    return {
      answer,
      steps,
      strategy: "react",
      durationMs: Date.now() - startTime,
      tokens: { prompt: promptTokens, completion: completionTokens, total: promptTokens + completionTokens },
      llmCalls,
      toolCalls,
      success,
    };
  }
}
