import { randomUUID } from "node:crypto";
import type {
  ReasoningStrategy,
  ReasoningConfig,
  ReasoningResult,
  ReasoningStep,
  ToolDef,
  ToolHandler,
  LLMBackend,
  ChatMessage,
} from "../types.js";

const COT_SYSTEM_SUFFIX = `

You are a reasoning agent that solves tasks using Chain-of-Thought reasoning.

Break down the problem into clear, logical steps. Think through each step carefully before moving to the next.

Format your response as a series of numbered reasoning steps:

Step 1: <reasoning>
Step 2: <reasoning>
...
Step N: <reasoning>

Final Answer: <your answer>

Rules:
- Show your work. Each step should build on the previous one.
- If you realize a step was wrong, explicitly correct it.
- Be precise and avoid skipping logical steps.
- State assumptions clearly.
`;

/**
 * Chain-of-Thought (CoT) strategy.
 *
 * Prompts the LLM to break down reasoning into explicit sequential steps.
 * Supports optional self-reflection where the model reviews its own chain.
 */
export class ChainOfThoughtStrategy implements ReasoningStrategy {
  readonly name = "cot" as const;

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

    const fullSystemPrompt = systemPrompt + COT_SYSTEM_SUFFIX;
    const messages: ChatMessage[] = [
      { role: "system", content: fullSystemPrompt },
      { role: "user", content: task },
    ];

    // Initial CoT generation
    const stepStart = Date.now();
    let response;
    try {
      response = await backend.complete(messages, {
        temperature: config.temperature ?? 0.3,
        maxTokens: 4096,
      });
    } catch (err) {
      const errorStep: ReasoningStep = {
        id: randomUUID(),
        index: 0,
        type: "error",
        content: `LLM call failed: ${err}`,
        confidence: 0,
        durationMs: Date.now() - stepStart,
        timestamp: new Date().toISOString(),
        metadata: {},
      };
      steps.push(errorStep);
      return this.buildResult("", steps, startTime, 0, 0, 1, false);
    }

    llmCalls++;
    totalPromptTokens += response.tokens?.prompt ?? 0;
    totalCompletionTokens += response.tokens?.completion ?? 0;

    // Parse the chain of thought into individual steps
    const parsedSteps = this.parseChain(response.content);
    for (const parsed of parsedSteps) {
      const step: ReasoningStep = {
        id: randomUUID(),
        index: steps.length,
        type: parsed.type,
        content: parsed.content,
        confidence: parsed.type === "answer" ? 0.85 : 0.7,
        durationMs: Date.now() - stepStart,
        timestamp: new Date().toISOString(),
        metadata: {},
      };
      steps.push(step);
      if (parsed.type === "thought") await config.hooks?.onThought?.(parsed.content);
      if (parsed.type === "answer") await config.hooks?.onAnswer?.(parsed.content);
      await config.hooks?.onStep?.(step);
    }

    messages.push({ role: "assistant", content: response.content });

    // Optional self-reflection pass
    if (config.reflection) {
      const reflectionResult = await this.selfReflect(messages, backend, config, steps);
      llmCalls += reflectionResult.llmCalls;
      totalPromptTokens += reflectionResult.promptTokens;
      totalCompletionTokens += reflectionResult.completionTokens;

      // If reflection produced a revised answer, use it
      if (reflectionResult.revisedAnswer) {
        const revisionStep: ReasoningStep = {
          id: randomUUID(),
          index: steps.length,
          type: "revision",
          content: reflectionResult.revisedAnswer,
          confidence: 0.9,
          durationMs: Date.now() - stepStart,
          timestamp: new Date().toISOString(),
          metadata: { reflectionTriggered: true },
        };
        steps.push(revisionStep);
        await config.hooks?.onStep?.(revisionStep);

        return this.buildResult(
          reflectionResult.revisedAnswer, steps, startTime,
          totalPromptTokens, totalCompletionTokens, llmCalls, true
        );
      }
    }

    // Extract final answer
    const answerStep = steps.find((s) => s.type === "answer");
    const answer = answerStep?.content ?? response.content;

    return this.buildResult(answer, steps, startTime, totalPromptTokens, totalCompletionTokens, llmCalls, true);
  }

  // ── Helpers ─────────────────────────────────────────

  private parseChain(content: string): Array<{ type: "thought" | "answer"; content: string }> {
    const results: Array<{ type: "thought" | "answer"; content: string }> = [];

    // Extract numbered steps
    const stepPattern = /Step\s+\d+:\s*([\s\S]*?)(?=Step\s+\d+:|Final Answer:|$)/gi;
    let match;
    while ((match = stepPattern.exec(content)) !== null) {
      const text = match[1].trim();
      if (text) results.push({ type: "thought", content: text });
    }

    // Extract final answer
    const answerMatch = content.match(/Final Answer:\s*([\s\S]*?)$/i);
    if (answerMatch) {
      results.push({ type: "answer", content: answerMatch[1].trim() });
    }

    // If no structured format found, treat the whole thing as one thought
    if (results.length === 0) {
      results.push({ type: "thought", content: content.trim() });
    }

    return results;
  }

  private async selfReflect(
    messages: ChatMessage[],
    backend: LLMBackend,
    config: ReasoningConfig,
    steps: ReasoningStep[]
  ): Promise<{
    revisedAnswer?: string;
    llmCalls: number;
    promptTokens: number;
    completionTokens: number;
  }> {
    const reflectionMessages: ChatMessage[] = [
      ...messages,
      {
        role: "user",
        content: `Review your reasoning chain above. Check for:
1. Logical errors or gaps
2. Incorrect assumptions
3. Missing considerations
4. Whether the final answer follows from the reasoning

If you find issues, provide a corrected answer prefixed with "Revised Answer:".
If the reasoning is sound, respond with "Reasoning verified. No changes needed."`,
      },
    ];

    try {
      const response = await backend.complete(reflectionMessages, {
        temperature: 0.2,
        maxTokens: 1024,
      });

      const reflectionStep: ReasoningStep = {
        id: randomUUID(),
        index: steps.length,
        type: "reflection",
        content: response.content,
        confidence: 0.8,
        durationMs: 0,
        tokens: response.tokens,
        timestamp: new Date().toISOString(),
        metadata: {},
      };
      steps.push(reflectionStep);
      await config.hooks?.onReflection?.(response.content);
      await config.hooks?.onStep?.(reflectionStep);

      const revisedMatch = response.content.match(/Revised Answer:\s*([\s\S]*?)$/i);

      return {
        revisedAnswer: revisedMatch ? revisedMatch[1].trim() : undefined,
        llmCalls: 1,
        promptTokens: response.tokens?.prompt ?? 0,
        completionTokens: response.tokens?.completion ?? 0,
      };
    } catch {
      return { llmCalls: 0, promptTokens: 0, completionTokens: 0 };
    }
  }

  private buildResult(
    answer: string,
    steps: ReasoningStep[],
    startTime: number,
    promptTokens: number,
    completionTokens: number,
    llmCalls: number,
    success: boolean
  ): ReasoningResult {
    return {
      answer,
      steps,
      strategy: "cot",
      durationMs: Date.now() - startTime,
      tokens: { prompt: promptTokens, completion: completionTokens, total: promptTokens + completionTokens },
      llmCalls,
      toolCalls: 0,
      success,
    };
  }
}
