/**
 * Clicky Proxy Worker
 *
 * Proxies requests to Claude and ElevenLabs APIs so the app never
 * ships with raw API keys. Keys are stored as Cloudflare secrets.
 *
 * Routes:
 *   POST /chat  → Anthropic Messages API (streaming)
 *   POST /tts   → ElevenLabs TTS API
 *   POST /transcribe-token → AssemblyAI temporary token
 */

interface Env {
  ANTHROPIC_API_KEY: string;
  ELEVENLABS_API_KEY: string;
  ELEVENLABS_VOICE_ID: string;
  ASSEMBLYAI_API_KEY: string;
  WORKER_AUTH_SECRET: string;
}

/** Models the app is allowed to use via the proxy. */
const ALLOWED_CLAUDE_MODELS = [
  "claude-sonnet-4-6",
  "claude-opus-4-6",
];

/** Hard cap on max_tokens to prevent cost abuse. */
const MAX_TOKENS_LIMIT = 4096;

/** Hard cap on TTS text length (characters) to prevent cost abuse. */
const MAX_TTS_TEXT_LENGTH = 5000;

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);

    if (request.method !== "POST") {
      return new Response("Method not allowed", { status: 405 });
    }

    // Authenticate every request with a shared secret so only the app
    // can use this proxy. Without this, anyone who discovers the Worker
    // URL could make unlimited API calls billed to the owner.
    if (!authenticateRequest(request, env)) {
      return new Response(
        JSON.stringify({ error: "Unauthorized" }),
        { status: 401, headers: { "content-type": "application/json" } }
      );
    }

    try {
      if (url.pathname === "/chat") {
        return await handleChat(request, env);
      }

      if (url.pathname === "/tts") {
        return await handleTTS(request, env);
      }

      if (url.pathname === "/transcribe-token") {
        return await handleTranscribeToken(env);
      }
    } catch (error) {
      console.error(`[${url.pathname}] Unhandled error:`, error);
      return new Response(
        JSON.stringify({ error: "Internal server error" }),
        { status: 500, headers: { "content-type": "application/json" } }
      );
    }

    return new Response("Not found", { status: 404 });
  },
};

/**
 * Validates the Bearer token in the Authorization header against the
 * WORKER_AUTH_SECRET. Returns false if the secret is not configured
 * or the token does not match.
 */
function authenticateRequest(request: Request, env: Env): boolean {
  if (!env.WORKER_AUTH_SECRET) {
    return false;
  }

  const authHeader = request.headers.get("authorization") ?? "";
  const token = authHeader.startsWith("Bearer ")
    ? authHeader.slice(7)
    : "";

  return token.length > 0 && token === env.WORKER_AUTH_SECRET;
}

async function handleChat(request: Request, env: Env): Promise<Response> {
  const body = await request.text();

  // Validate the request body before forwarding to prevent abuse
  // (e.g. using expensive models or requesting excessive tokens).
  const validationError = validateChatRequestBody(body);
  if (validationError) {
    return new Response(
      JSON.stringify({ error: validationError }),
      { status: 400, headers: { "content-type": "application/json" } }
    );
  }

  const response = await fetch("https://api.anthropic.com/v1/messages", {
    method: "POST",
    headers: {
      "x-api-key": env.ANTHROPIC_API_KEY,
      "anthropic-version": "2023-06-01",
      "content-type": "application/json",
    },
    body,
  });

  if (!response.ok) {
    const errorBody = await response.text();
    console.error(`[/chat] Anthropic API error ${response.status}: ${errorBody}`);
    return new Response(
      JSON.stringify({ error: `Upstream API error (${response.status})` }),
      { status: response.status, headers: { "content-type": "application/json" } }
    );
  }

  return new Response(response.body, {
    status: response.status,
    headers: {
      "content-type": response.headers.get("content-type") || "text/event-stream",
      "cache-control": "no-cache",
    },
  });
}

/**
 * Validates the /chat request body: checks the model is in the allowlist
 * and max_tokens does not exceed the configured limit.
 */
function validateChatRequestBody(body: string): string | null {
  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(body);
  } catch {
    return "Invalid JSON body";
  }

  const model = parsed.model;
  if (typeof model !== "string" || !ALLOWED_CLAUDE_MODELS.includes(model)) {
    return `Model not allowed. Allowed models: ${ALLOWED_CLAUDE_MODELS.join(", ")}`;
  }

  const maxTokens = parsed.max_tokens;
  if (typeof maxTokens === "number" && maxTokens > MAX_TOKENS_LIMIT) {
    return `max_tokens exceeds limit of ${MAX_TOKENS_LIMIT}`;
  }

  return null;
}

async function handleTranscribeToken(env: Env): Promise<Response> {
  const response = await fetch(
    "https://streaming.assemblyai.com/v3/token?expires_in_seconds=480",
    {
      method: "GET",
      headers: {
        authorization: env.ASSEMBLYAI_API_KEY,
      },
    }
  );

  if (!response.ok) {
    const errorBody = await response.text();
    console.error(`[/transcribe-token] AssemblyAI token error ${response.status}: ${errorBody}`);
    return new Response(
      JSON.stringify({ error: `Token request failed (${response.status})` }),
      { status: response.status, headers: { "content-type": "application/json" } }
    );
  }

  const data = await response.text();
  return new Response(data, {
    status: 200,
    headers: { "content-type": "application/json" },
  });
}

async function handleTTS(request: Request, env: Env): Promise<Response> {
  const body = await request.text();
  const voiceId = env.ELEVENLABS_VOICE_ID;

  // Validate TTS request body to prevent abuse via excessively long text.
  const ttsValidationError = validateTTSRequestBody(body);
  if (ttsValidationError) {
    return new Response(
      JSON.stringify({ error: ttsValidationError }),
      { status: 400, headers: { "content-type": "application/json" } }
    );
  }

  const response = await fetch(
    `https://api.elevenlabs.io/v1/text-to-speech/${voiceId}`,
    {
      method: "POST",
      headers: {
        "xi-api-key": env.ELEVENLABS_API_KEY,
        "content-type": "application/json",
        accept: "audio/mpeg",
      },
      body,
    }
  );

  if (!response.ok) {
    const errorBody = await response.text();
    console.error(`[/tts] ElevenLabs API error ${response.status}: ${errorBody}`);
    return new Response(
      JSON.stringify({ error: `TTS API error (${response.status})` }),
      { status: response.status, headers: { "content-type": "application/json" } }
    );
  }

  return new Response(response.body, {
    status: response.status,
    headers: {
      "content-type": response.headers.get("content-type") || "audio/mpeg",
    },
  });
}

/**
 * Validates the /tts request body: checks that text is present and not
 * excessively long to prevent cost abuse.
 */
function validateTTSRequestBody(body: string): string | null {
  let parsed: Record<string, unknown>;
  try {
    parsed = JSON.parse(body);
  } catch {
    return "Invalid JSON body";
  }

  const text = parsed.text;
  if (typeof text !== "string" || text.trim().length === 0) {
    return "Missing or empty text field";
  }

  if (text.length > MAX_TTS_TEXT_LENGTH) {
    return `Text exceeds maximum length of ${MAX_TTS_TEXT_LENGTH} characters`;
  }

  return null;
}
