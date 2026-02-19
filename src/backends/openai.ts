import type { LLMBackend, ChatMessage, CompletionOptions, LLMResponse } from "../types.js";

/**
 * OpenAI-compatible LLM backend.
 * Works with OpenAI, Venice, Groq, Ollama, agents.eco, or any compatible API.
 */
export class OpenAIBackend implements LLMBackend {
  readonly name: string;
  private apiKey: string;
  private baseUrl: string;
  private model: string;

  constructor(config: {
    name?: string;
    apiKey: string;
    baseUrl: string;
    model: string;
  }) {
    this.name = config.name ?? "openai";
    this.apiKey = config.apiKey;
    this.baseUrl = config.baseUrl.replace(/\/$/, "");
    this.model = config.model;
  }

  async complete(messages: ChatMessage[], options?: CompletionOptions): Promise<LLMResponse> {
    const body: Record<string, unknown> = {
      model: this.model,
      messages: messages.map((m) => {
        const msg: Record<string, unknown> = { role: m.role, content: m.content };
        if (m.name) msg.name = m.name;
        if (m.tool_calls) msg.tool_calls = m.tool_calls;
        if (m.tool_call_id) msg.tool_call_id = m.tool_call_id;
        return msg;
      }),
      temperature: options?.temperature ?? 0.3,
      max_tokens: options?.maxTokens ?? 2048,
    };

    if (options?.stop) body.stop = options.stop;

    const res = await fetch(`${this.baseUrl}/chat/completions`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(this.apiKey ? { Authorization: `Bearer ${this.apiKey}` } : {}),
      },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`LLM API error (${res.status}): ${errText}`);
    }

    const data = await res.json() as {
      choices: Array<{
        message: {
          content: string | null;
          tool_calls?: Array<{
            id: string;
            type: string;
            function: { name: string; arguments: string };
          }>;
        };
        finish_reason: string;
      }>;
      usage?: { prompt_tokens: number; completion_tokens: number };
    };

    const choice = data.choices[0];
    const toolCalls = choice.message.tool_calls?.map((tc) => ({
      name: tc.function.name,
      arguments: JSON.parse(tc.function.arguments),
    }));

    return {
      content: choice.message.content ?? "",
      toolCalls,
      tokens: data.usage
        ? { prompt: data.usage.prompt_tokens, completion: data.usage.completion_tokens }
        : undefined,
      finishReason: choice.finish_reason as LLMResponse["finishReason"],
    };
  }
}

// ── Pre-configured backends ─────────────────────────────

export function openaiBackend(apiKey: string, model: string = "gpt-4o"): OpenAIBackend {
  return new OpenAIBackend({ name: "openai", apiKey, baseUrl: "https://api.openai.com/v1", model });
}

export function veniceBackend(apiKey: string, model: string = "qwen3-4b"): OpenAIBackend {
  return new OpenAIBackend({ name: "venice", apiKey, baseUrl: "https://api.venice.ai/api/v1", model });
}

export function groqBackend(apiKey: string, model: string = "llama-3.3-70b-versatile"): OpenAIBackend {
  return new OpenAIBackend({ name: "groq", apiKey, baseUrl: "https://api.groq.com/openai/v1", model });
}

export function ollamaBackend(model: string = "llama3.2", baseUrl: string = "http://localhost:11434/v1"): OpenAIBackend {
  return new OpenAIBackend({ name: "ollama", apiKey: "", baseUrl, model });
}

export function agentsEcoBackend(apiKey: string, model: string = "qwen3-4b"): OpenAIBackend {
  return new OpenAIBackend({
    name: "agents.eco",
    apiKey,
    baseUrl: "https://agents-eco-dfc6baa9f955.herokuapp.com/v1",
    model,
  });
}
