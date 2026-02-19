import type { LLMBackend, ChatMessage, CompletionOptions, LLMResponse } from "../types.js";

/**
 * HuggingFace Inference API backend.
 *
 * Supports:
 * - HuggingFace Inference API (serverless)
 * - HuggingFace Inference Endpoints (dedicated)
 * - Text Generation Inference (TGI) self-hosted
 *
 * Compatible with SmolAgents-style models that support chat completions.
 * Works with models like Qwen, Llama, Mistral, DeepSeek, etc.
 *
 * API docs: https://huggingface.co/docs/api-inference/
 */
export class HuggingFaceBackend implements LLMBackend {
  readonly name = "huggingface";
  private apiKey: string;
  private model: string;
  private baseUrl: string;
  private useTGI: boolean;

  constructor(config: {
    apiKey: string;
    model: string;
    /** Custom endpoint URL (for Inference Endpoints or self-hosted TGI) */
    baseUrl?: string;
    /** Use Text Generation Inference API format (default: auto-detect) */
    useTGI?: boolean;
  }) {
    this.apiKey = config.apiKey;
    this.model = config.model;
    this.useTGI = config.useTGI ?? false;

    if (config.baseUrl) {
      this.baseUrl = config.baseUrl.replace(/\/$/, "");
      this.useTGI = config.useTGI ?? true;
    } else {
      this.baseUrl = "https://api-inference.huggingface.co/models";
    }
  }

  async complete(messages: ChatMessage[], options?: CompletionOptions): Promise<LLMResponse> {
    if (this.useTGI) {
      return this.completeTGI(messages, options);
    }
    return this.completeInferenceAPI(messages, options);
  }

  /**
   * HuggingFace Inference API (serverless).
   * Uses the /models/{model} endpoint with chat-style input.
   */
  private async completeInferenceAPI(
    messages: ChatMessage[],
    options?: CompletionOptions
  ): Promise<LLMResponse> {
    const url = `${this.baseUrl}/${this.model}/v1/chat/completions`;

    const body: Record<string, unknown> = {
      model: this.model,
      messages: messages.map((m) => ({ role: m.role, content: m.content })),
      temperature: options?.temperature ?? 0.3,
      max_tokens: options?.maxTokens ?? 2048,
      stream: false,
    };

    if (options?.stop) body.stop = options.stop;

    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        Authorization: `Bearer ${this.apiKey}`,
      },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      const errText = await res.text();

      // Handle model loading
      if (res.status === 503) {
        throw new Error(`Model '${this.model}' is loading. Please retry in a few seconds. ${errText}`);
      }

      throw new Error(`HuggingFace API error (${res.status}): ${errText}`);
    }

    const data = await res.json() as {
      choices: Array<{
        message: { content: string };
        finish_reason: string;
      }>;
      usage?: { prompt_tokens: number; completion_tokens: number };
    };

    const choice = data.choices[0];

    return {
      content: choice.message.content ?? "",
      tokens: data.usage
        ? { prompt: data.usage.prompt_tokens, completion: data.usage.completion_tokens }
        : undefined,
      finishReason: choice.finish_reason as LLMResponse["finishReason"],
    };
  }

  /**
   * Text Generation Inference (TGI) / Inference Endpoints.
   * Uses the OpenAI-compatible /v1/chat/completions endpoint.
   */
  private async completeTGI(
    messages: ChatMessage[],
    options?: CompletionOptions
  ): Promise<LLMResponse> {
    const url = `${this.baseUrl}/v1/chat/completions`;

    const body: Record<string, unknown> = {
      model: this.model,
      messages: messages.map((m) => ({ role: m.role, content: m.content })),
      temperature: options?.temperature ?? 0.3,
      max_tokens: options?.maxTokens ?? 2048,
      stream: false,
    };

    if (options?.stop) body.stop = options.stop;

    const res = await fetch(url, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        ...(this.apiKey ? { Authorization: `Bearer ${this.apiKey}` } : {}),
      },
      body: JSON.stringify(body),
    });

    if (!res.ok) {
      const errText = await res.text();
      throw new Error(`TGI API error (${res.status}): ${errText}`);
    }

    const data = await res.json() as {
      choices: Array<{
        message: { content: string };
        finish_reason: string;
      }>;
      usage?: { prompt_tokens: number; completion_tokens: number };
    };

    const choice = data.choices[0];

    return {
      content: choice.message.content ?? "",
      tokens: data.usage
        ? { prompt: data.usage.prompt_tokens, completion: data.usage.completion_tokens }
        : undefined,
      finishReason: choice.finish_reason as LLMResponse["finishReason"],
    };
  }
}

// ── Pre-configured backends ─────────────────────────────

/**
 * Use a HuggingFace model via the serverless Inference API.
 * Good for: quick prototyping, small models, no infrastructure needed.
 */
export function hfInferenceBackend(
  apiKey: string,
  model: string = "Qwen/Qwen2.5-72B-Instruct"
): HuggingFaceBackend {
  return new HuggingFaceBackend({ apiKey, model });
}

/**
 * Use a HuggingFace Inference Endpoint (dedicated).
 * Good for: production, guaranteed availability, custom models.
 */
export function hfEndpointBackend(
  apiKey: string,
  endpointUrl: string,
  model: string = "tgi"
): HuggingFaceBackend {
  return new HuggingFaceBackend({ apiKey, model, baseUrl: endpointUrl, useTGI: true });
}

/**
 * Use a self-hosted TGI instance.
 * Good for: full control, private deployment, GPU servers.
 */
export function tgiBackend(
  baseUrl: string = "http://localhost:8080",
  model: string = "tgi"
): HuggingFaceBackend {
  return new HuggingFaceBackend({ apiKey: "", model, baseUrl, useTGI: true });
}

/**
 * SmolAgents-recommended models for reasoning tasks.
 */
export const SMOLAGENTS_MODELS = {
  /** Best open reasoning model */
  qwen72b: "Qwen/Qwen2.5-72B-Instruct",
  /** Good balance of speed and quality */
  qwen32b: "Qwen/Qwen2.5-32B-Instruct",
  /** Fast, good for simple tasks */
  qwen7b: "Qwen/Qwen2.5-7B-Instruct",
  /** Strong reasoning, open weights */
  llama70b: "meta-llama/Llama-3.3-70B-Instruct",
  /** Fast Llama variant */
  llama8b: "meta-llama/Llama-3.1-8B-Instruct",
  /** Code-focused reasoning */
  deepseek: "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B",
  /** Compact but capable */
  mistral: "mistralai/Mistral-Small-24B-Instruct-2501",
} as const;
