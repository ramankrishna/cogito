import { randomUUID } from "node:crypto";
import type {
  ReasoningStrategy,
  ReasoningConfig,
  ReasoningResult,
  ReasoningStep,
  ThoughtBranch,
  ToTConfig,
  ToolDef,
  ToolHandler,
  LLMBackend,
  ChatMessage,
} from "../types.js";

const TOT_GENERATE_PROMPT = `Given the problem and the current reasoning path, generate {branchFactor} distinct next reasoning steps.
Each step should explore a different approach or angle.

Format each as:
Option 1: <reasoning step>
Option 2: <reasoning step>
...

Be creative and consider diverse approaches.`;

const TOT_EVALUATE_PROMPT = `Evaluate the following reasoning step on a scale of 0.0 to 1.0.
Consider: logical soundness, relevance to the problem, likelihood of leading to a correct answer, and novelty.

Reasoning step: {thought}

Respond with only a number between 0.0 and 1.0.`;

const TOT_SOLVE_PROMPT = `Based on the following reasoning path, provide a final answer.

Reasoning path:
{path}

Final Answer:`;

/**
 * Tree-of-Thought (ToT) strategy.
 *
 * Explores multiple reasoning paths in a tree structure.
 * Uses beam search to keep the top-k most promising branches.
 * Each branch is scored by the LLM or a heuristic.
 */
export class TreeOfThoughtStrategy implements ReasoningStrategy {
  readonly name = "tot" as const;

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

    const totConfig = config as ToTConfig;
    const branchFactor = totConfig.branchFactor ?? 3;
    const maxDepth = totConfig.maxDepth ?? 4;
    const beamWidth = totConfig.beamWidth ?? 2;

    // Root node
    const root: ThoughtBranch = {
      id: randomUUID(),
      thought: task,
      score: 1.0,
      depth: 0,
      children: [],
      isTerminal: false,
    };

    // Beam search
    let currentBeam: ThoughtBranch[] = [root];

    for (let depth = 1; depth <= maxDepth; depth++) {
      const allCandidates: ThoughtBranch[] = [];

      for (const parent of currentBeam) {
        // Generate branches
        const path = this.getPath(root, parent.id);
        const branches = await this.generateBranches(
          task, systemPrompt, path, branchFactor, backend
        );
        llmCalls++;
        totalPromptTokens += branches.tokens.prompt;
        totalCompletionTokens += branches.tokens.completion;

        // Score each branch
        for (const thought of branches.thoughts) {
          let score: number;
          if (totConfig.scoringMethod === "heuristic") {
            score = this.heuristicScore(thought, path);
          } else {
            const scoreResult = await this.llmScore(thought, backend);
            score = scoreResult.score;
            llmCalls++;
            totalPromptTokens += scoreResult.tokens.prompt;
            totalCompletionTokens += scoreResult.tokens.completion;
          }

          const branch: ThoughtBranch = {
            id: randomUUID(),
            parentId: parent.id,
            thought,
            score,
            depth,
            children: [],
            isTerminal: depth === maxDepth,
          };

          parent.children.push(branch);
          allCandidates.push(branch);

          // Record step
          const step: ReasoningStep = {
            id: randomUUID(),
            index: steps.length,
            type: "thought",
            content: `[Depth ${depth}, Score ${score.toFixed(2)}] ${thought}`,
            confidence: score,
            durationMs: 0,
            timestamp: new Date().toISOString(),
            metadata: { depth, branchId: branch.id, parentId: parent.id },
          };
          steps.push(step);
          await config.hooks?.onThought?.(thought);
          await config.hooks?.onStep?.(step);
        }
      }

      // Beam selection: keep top-k branches
      allCandidates.sort((a, b) => b.score - a.score);
      currentBeam = allCandidates.slice(0, beamWidth);

      if (config.verbose) {
        console.log(`[ToT Depth ${depth}] ${allCandidates.length} candidates, kept top ${beamWidth}`);
        for (const b of currentBeam) {
          console.log(`  Score ${b.score.toFixed(2)}: ${b.thought.slice(0, 80)}`);
        }
      }
    }

    // Get the best terminal branch and solve
    const bestBranch = currentBeam[0];
    if (!bestBranch) {
      return this.buildResult("Unable to find a solution.", steps, startTime, totalPromptTokens, totalCompletionTokens, llmCalls, false);
    }

    const bestPath = this.getPath(root, bestBranch.id);
    const solveResult = await this.solve(task, systemPrompt, bestPath, backend);
    llmCalls++;
    totalPromptTokens += solveResult.tokens.prompt;
    totalCompletionTokens += solveResult.tokens.completion;

    const answerStep: ReasoningStep = {
      id: randomUUID(),
      index: steps.length,
      type: "answer",
      content: solveResult.answer,
      confidence: bestBranch.score,
      durationMs: Date.now() - startTime,
      timestamp: new Date().toISOString(),
      metadata: { bestBranchId: bestBranch.id, pathLength: bestPath.length },
    };
    steps.push(answerStep);
    await config.hooks?.onAnswer?.(solveResult.answer);
    await config.hooks?.onStep?.(answerStep);

    return this.buildResult(solveResult.answer, steps, startTime, totalPromptTokens, totalCompletionTokens, llmCalls, true);
  }

  // ── Branch Generation ───────────────────────────────

  private async generateBranches(
    task: string,
    systemPrompt: string,
    path: string[],
    branchFactor: number,
    backend: LLMBackend
  ): Promise<{ thoughts: string[]; tokens: { prompt: number; completion: number } }> {
    const pathStr = path.length > 0
      ? `Current reasoning path:\n${path.map((p, i) => `${i + 1}. ${p}`).join("\n")}\n\n`
      : "";

    const prompt = TOT_GENERATE_PROMPT.replace("{branchFactor}", String(branchFactor));

    const messages: ChatMessage[] = [
      { role: "system", content: systemPrompt },
      { role: "user", content: `Problem: ${task}\n\n${pathStr}${prompt}` },
    ];

    const response = await backend.complete(messages, { temperature: 0.8, maxTokens: 1024 });

    // Parse options
    const thoughts: string[] = [];
    const optionPattern = /Option\s+\d+:\s*([\s\S]*?)(?=Option\s+\d+:|$)/gi;
    let match;
    while ((match = optionPattern.exec(response.content)) !== null) {
      const text = match[1].trim();
      if (text) thoughts.push(text);
    }

    // Fallback: split by newlines if no options found
    if (thoughts.length === 0) {
      const lines = response.content.split("\n").filter((l) => l.trim().length > 10);
      thoughts.push(...lines.slice(0, branchFactor));
    }

    return {
      thoughts: thoughts.slice(0, branchFactor),
      tokens: { prompt: response.tokens?.prompt ?? 0, completion: response.tokens?.completion ?? 0 },
    };
  }

  // ── Scoring ─────────────────────────────────────────

  private async llmScore(
    thought: string,
    backend: LLMBackend
  ): Promise<{ score: number; tokens: { prompt: number; completion: number } }> {
    const prompt = TOT_EVALUATE_PROMPT.replace("{thought}", thought);
    const messages: ChatMessage[] = [{ role: "user", content: prompt }];

    try {
      const response = await backend.complete(messages, { temperature: 0.1, maxTokens: 16 });
      const scoreMatch = response.content.match(/(\d+\.?\d*)/);
      const score = scoreMatch ? Math.max(0, Math.min(1, parseFloat(scoreMatch[1]))) : 0.5;
      return {
        score,
        tokens: { prompt: response.tokens?.prompt ?? 0, completion: response.tokens?.completion ?? 0 },
      };
    } catch {
      return { score: 0.5, tokens: { prompt: 0, completion: 0 } };
    }
  }

  private heuristicScore(thought: string, path: string[]): number {
    let score = 0.5;

    // Length bonus (not too short, not too long)
    const words = thought.split(/\s+/).length;
    if (words >= 10 && words <= 100) score += 0.1;

    // Novelty: penalize if too similar to existing path
    for (const p of path) {
      const overlap = this.wordOverlap(thought, p);
      if (overlap > 0.8) score -= 0.2;
    }

    // Structure bonus: contains reasoning indicators
    const indicators = ["because", "therefore", "however", "if", "then", "since", "given"];
    for (const ind of indicators) {
      if (thought.toLowerCase().includes(ind)) {
        score += 0.05;
        break;
      }
    }

    return Math.max(0, Math.min(1, score));
  }

  private wordOverlap(a: string, b: string): number {
    const wordsA = new Set(a.toLowerCase().split(/\s+/));
    const wordsB = new Set(b.toLowerCase().split(/\s+/));
    let overlap = 0;
    for (const w of wordsA) {
      if (wordsB.has(w)) overlap++;
    }
    return overlap / Math.max(wordsA.size, wordsB.size);
  }

  // ── Solve ───────────────────────────────────────────

  private async solve(
    task: string,
    systemPrompt: string,
    path: string[],
    backend: LLMBackend
  ): Promise<{ answer: string; tokens: { prompt: number; completion: number } }> {
    const pathStr = path.map((p, i) => `${i + 1}. ${p}`).join("\n");
    const prompt = TOT_SOLVE_PROMPT.replace("{path}", pathStr);

    const messages: ChatMessage[] = [
      { role: "system", content: systemPrompt },
      { role: "user", content: `Problem: ${task}\n\n${prompt}` },
    ];

    const response = await backend.complete(messages, { temperature: 0.2, maxTokens: 1024 });
    const answerMatch = response.content.match(/Final Answer:\s*([\s\S]*?)$/i);
    const answer = answerMatch ? answerMatch[1].trim() : response.content.trim();

    return {
      answer,
      tokens: { prompt: response.tokens?.prompt ?? 0, completion: response.tokens?.completion ?? 0 },
    };
  }

  // ── Path Extraction ─────────────────────────────────

  private getPath(root: ThoughtBranch, targetId: string): string[] {
    const path: string[] = [];
    const found = this.findBranch(root, targetId, path);
    if (found) return path.map((id) => this.findBranchById(root, id)?.thought ?? "").filter(Boolean);
    return [];
  }

  private findBranch(node: ThoughtBranch, targetId: string, path: string[]): boolean {
    path.push(node.id);
    if (node.id === targetId) return true;
    for (const child of node.children) {
      if (this.findBranch(child, targetId, path)) return true;
    }
    path.pop();
    return false;
  }

  private findBranchById(node: ThoughtBranch, id: string): ThoughtBranch | null {
    if (node.id === id) return node;
    for (const child of node.children) {
      const found = this.findBranchById(child, id);
      if (found) return found;
    }
    return null;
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
      strategy: "tot",
      durationMs: Date.now() - startTime,
      tokens: { prompt: promptTokens, completion: completionTokens, total: promptTokens + completionTokens },
      llmCalls,
      toolCalls: 0,
      success,
    };
  }
}
