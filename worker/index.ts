// algorithmic-arts-community worker — Google-SSO-gated proxy for
// comments on content in the Algorithmic Arts imprint. Every piece
// of content is one GitHub Issue in its own content repo (e.g.
// Binary-Blender/secret-life-of-ai/issues/1 for the album's comment
// thread); comments on that piece = comments on that Issue. Same
// Google identity + bot-attribution shape as the Foundry community
// worker, but the target (owner, repo, issue) travels with each
// request instead of being hard-coded.
//
// Reads are unauthenticated. Writes require a valid Google ID token
// whose `aud` matches one of the allowlisted client IDs.

interface Env {
  /** Classic PAT — bot posting on any Binary-Blender content repo. */
  GITHUB_TOKEN: string;
  /** Comma-separated allowlist of Google OAuth client IDs. */
  GOOGLE_CLIENT_IDS: string;
  /** KV: per-user like state + per-content counter for the ♡ button. */
  AA_LIKES: KVNamespace;
  /** KV: user-authored links between content items ("this reminded me of…"). */
  AA_LINKS: KVNamespace;
  /** KV: cached responses from external content sources (RSS / YouTube / etc.). */
  AA_EXTERNAL: KVNamespace;
  /** KV: dream-machine rate-limit counters (generation is all this worker does). */
  AA_DREAMS: KVNamespace;
  /** HF token — Bearer for the private BabyAI Space (image generation). */
  HF_TOKEN: string;
  /** Optional: shared secret that lifts the dream machine's daily caps for the
   *  holder. Unset means nobody is admin — never that everybody is. */
  DREAM_ADMIN_KEY?: string;
  /** Optional: YouTube Data API v3 key. If unset, /api/external?type=youtube-channel returns 503. */
  YOUTUBE_API_KEY?: string;
  /** Optional: Spotify Developer app credentials for Client Credentials flow. */
  SPOTIFY_CLIENT_ID?: string;
  SPOTIFY_CLIENT_SECRET?: string;
  /** Optional: the imprint's Bluesky handle + app password for outbound (POSSE) syndication. */
  BLUESKY_HANDLE?: string;
  BLUESKY_APP_PASSWORD?: string;
}

const COMMENTS_PREFIX = "/api/comments";
const LIKES_PREFIX    = "/api/likes";
const REGISTER_PREFIX = "/api/register";
const LINKS_PREFIX    = "/api/links";
const EXTERNAL_PREFIX = "/api/external";
const PUBLISH_PREFIX  = "/api/publish";
const FEED_PREFIX     = "/api/feed";
const DREAM_PREFIX    = "/api/dream";
const ANIMATE_PREFIX  = "/api/animate";
const SPEAK_PREFIX    = "/api/speak";

// The dream machine — the imprint's free text-to-image generator. Anonymous,
// bounded by deterministic daily caps instead of guardrail theater. The
// worker ONLY generates: images are returned to the browser and never
// stored on our side. Galleries are per-user git repos committed to
// directly from the browser (Pattern B, BKA-style: the user's repo IS
// the platform) — so there is no shared wall to moderate.
const BABYAI_IMAGES_URL = "https://novasynchris-babyai.hf.space/v1/images/generations";
const DREAM_IP_DAILY     = 12;
const DREAM_GLOBAL_DAILY = 360;
const DREAM_SIZES = new Set(["1024x1024", "832x1216", "1216x832", "1344x768", "768x1344"]);
// HF sleeps the BabyAI Space once it has been idle long enough. The first
// request after that doesn't fail so much as arrive early: the Space's router
// answers 503 while the container boots, and the boot finishes seconds later.
// Passing that 503 straight to the browser turned a nap into an outage, so we
// wait through it instead. The budget sits comfortably under Cloudflare's
// ~100s ceiling on the client connection, so we always answer before the edge
// gives up on us. cron-hub pings the Space every 15 min to keep this cold path
// rare; this is what happens when it happens anyway.
// One attempt, generous timeout. The timeout is for the slow *success* case,
// not for retries: a healthy 1024x1024 takes ~9s, and HF sometimes holds the
// connection open through a cold boot and then serves a 200 (~32s observed).
const DREAM_ATTEMPT_MS = 45_000;
// The sovereign Space, and how often we're willing to tell it to get up.
// HF's wake-on-request does not fire for this call — a sleeping Space answers
// 503 in under half a second without booting — so a visitor who waits politely
// waits forever. We ask the control plane instead, at most once every few
// minutes so a crowd can't turn one nap into a restart storm.
const BABYAI_SPACE_ID        = "novasynchris/babyai";
const DREAM_WAKE_THROTTLE_S  = 300;
// How long the per-day backend tallies live. 30 days, day-keyed, so the keys
// expire themselves and there's always about a month of history to look back on.
const DREAM_BACKEND_TTL_S    = 2_592_000;
// The sovereign GPU, called directly.
//
// The images used to go page → worker → BabyAI → flux-schnell. That middle hop
// is a Space calling a Space over the public hf.space proxy, and HF rate-limits
// it: the BabyAI container earns a persistent 429 after modest volume and only
// a restart clears it (2026-09-11/12, 29 consecutive fallbacks, zero sovereign
// successes, while the same token hand-run from a terminal worked every time).
// So the worker now speaks the Gradio REST protocol itself. BabyAI stays in the
// chain only as the metered fallback it always was.
//
// Three models behind one door, all with the same `infer` call. Only Flux has
// the BabyAI fallback: someone who asked for Qwen must get Qwen or an error,
// never a Flux picture with the wrong name on it. Without a fallback to leave
// time for, the other two may wait nearly to Cloudflare's ~100 s.
const IMAGE_MODELS = {
  flux: { spaceId: "novasynchris/flux-schnell", steps: 4,  attemptMs: 35_000 },  // a 4-step model; more is waste
  qwen: { spaceId: "novasynchris/qwen-image",   steps: 8,  attemptMs: 80_000 },  // 3 s warm, 9 s cold (2026-12-22)
  sd15: { spaceId: "novasynchris/sd15-lora",    steps: 28, attemptMs: 80_000 },  // first use of a LoRA downloads it
} as const;
type ImageModel = keyof typeof IMAGE_MODELS;
const inferUrl = (spaceId: string) => `https://${spaceId.replace("/", "-")}.hf.space/gradio_api/call/infer`;
// Qwen runs on the full 96 GB card at 2x quota, from the pool video also uses.
const QWEN_GLOBAL_DAILY = 60;
// LoRAs load by link, for the house only: it means running a file the caller
// chose on our GPU. The Space checks the file itself; this checks the link.
const LORA_LINK = /^https:\/\/huggingface\.co\/[\w.-]+\/[\w.-]+\/(?:blob|resolve)\/[\w.-]+\/[\w./ -]+\.safetensors$/;
const LORA_MAX_STRENGTH = 1.5;

// Image-to-video: Wan 2.2 I2V-A14B on our own ZeroGPU Space, called directly
// from the edge for the same reason the images are (Space→Space gets a
// persistent 429). The recipe — Lightx2v step-distillation LoRA, FP8
// transformers, sm120 AoT kernels — makes a 5 s clip in ~32 s wall time
// (measured 2026-09-18, cold and warm alike).
//
// Video is far dearer than a still. The Space runs `size="xlarge"`, the full
// 96 GB card, which costs 2x quota per second; call it roughly a minute of the
// 40-minute daily ZeroGPU pool per clip. That pool is shared with the Dream
// Machine's images, so the caps below are set to fit beside them, not alone.
const WAN_SPACE_ID         = "novasynchris/wan-i2v";
const WAN_GENERATE_URL     = "https://novasynchris-wan-i2v.hf.space/gradio_api/call/generate_video";
const WAN_STEPS            = 4;       // what the distillation LoRA is tuned for
const WAN_CLIP_URL         = "https://novasynchris-wan-i2v.hf.space/gradio_api/call/generate_clip";
const WAN_JOIN_URL         = "https://novasynchris-wan-i2v.hf.space/gradio_api/call/join_clips";
const WAN_MIN_SECONDS      = 1.0;
const WAN_MAX_SECONDS      = 5.0;     // 80 frames at 16 fps — the model's ceiling
const WAN_ATTEMPT_MS       = 80_000;  // ~32 s measured, under Cloudflare's ~100 s
const ANIMATE_IP_DAILY     = 3;
const ANIMATE_GLOBAL_DAILY = 10;
const ANIMATE_MAX_IMAGE    = 8_000_000;  // chars of data URL — the page downsizes first
// Longer videos are clips joined end to end. Joining costs no GPU, only CPU and
// bandwidth, so it has its own looser counter: enough to rejoin after an undo.
// The size cap is about this Worker's 128 MB: the clips sit in memory as the
// request, the parsed body and the upstream body at once.
const JOIN_MAX_CLIPS       = 4;           // 20 seconds; drift shows beyond that
const JOIN_MAX_CHARS       = 20_000_000;  // all clips together, as data URLs
const JOIN_ATTEMPT_MS      = 45_000;
const JOIN_IP_DAILY        = 20;

// Text to speech: Chatterbox (MIT) on our own ZeroGPU Space. The cheapest of
// the three by a wide margin — plain `@spaces.GPU`, so the 48 GB half-card at
// 1x quota, and 2-3 s warm for a sentence. Call it a few seconds of the daily
// pool per utterance against a video clip's minute, which is why the caps here
// are generous where the video caps are not.
//
// 300 characters is the model's own ceiling, not ours: the Space raises an
// error above it. That's roughly 15 seconds of speech.
const CHATTERBOX_SPACE_ID  = "novasynchris/chatterbox-tts";
const CHATTERBOX_SPEAK_URL = "https://novasynchris-chatterbox-tts.hf.space/gradio_api/call/speak";
const SPEAK_MAX_CHARS      = 300;
const SPEAK_ATTEMPT_MS     = 45_000;
const SPEAK_IP_DAILY       = 15;
const SPEAK_GLOBAL_DAILY   = 100;
// The 23 the multilingual checkpoint was trained on. Anything else would be
// silently mispronounced rather than refused, so refuse it here.
const SPEAK_LANGS = new Set(["en","ar","da","de","el","es","fi","fr","he","hi","it","ja",
  "ko","ms","nl","no","pl","pt","ru","sv","sw","tr","zh"]);
// A cloned voice: the caller sends a few seconds of someone speaking and the
// reading comes back in that voice. The clip is passed to the Space and
// discarded there; nothing about it is stored, here or anywhere else.
//
// The page re-encodes to 10 seconds of 24 kHz mono WAV before sending, which is
// ~640 KB of base64. The cap leaves room for that and little else — the model
// conditions on six seconds, so a bigger clip is bytes with nothing to buy.
const SPEAK_MAX_VOICE   = 1_400_000;
const SPEAK_VOICE_DATA  = /^data:audio\/(wav|x-wav|wave|vnd\.wave|mpeg|mp3|mp4|aac|ogg|flac|x-flac|webm);base64,[A-Za-z0-9+/=]+$/;
// An https clip is allowed only from raw.githubusercontent.com. The Space
// fetches whatever URL it is handed, and this worker is the only thing standing
// between that fetch and the open internet; a visitor's own repo is the one
// place a Dream Machine voice legitimately lives.
const SPEAK_VOICE_HOST  = "raw.githubusercontent.com";

// Owned posts (POSSE origin) live in posts.json at the root of the content repo —
// git-as-database, same shape as creators.json. The canonical URL of every post
// points back to the owned site; the silos only ever get syndicated copies.
const POSTS_FILE_PATH = "posts.json";
const SITE_BASE       = "https://algorithmic-arts.binary-blender.com";

const INDEX_REPO_OWNER = "Binary-Blender";
const INDEX_REPO_NAME  = "algorithmic-arts-index";
const INDEX_FILE_PATH  = "creators.json";

const VALID_CREATOR_TYPES = new Set(["author", "musician", "artist", "photographer", "filmmaker", "band"]);
const SLUG_RE = /^[a-z0-9][a-z0-9-]{1,39}$/;
const REPO_RE = /^([A-Za-z0-9._-]+)\/([A-Za-z0-9._-]+)$/;

// Repos the platform recognizes. Anything not on this list gets 403 —
// the bot won't post to arbitrary repos even if someone crafts a request.
// Every new creator repo goes here; content_slug is stable per repo.
const REPO_ALLOWLIST: Record<string, { owner: string; repo: string }> = {
  "secret-life-of-ai":            { owner: "Binary-Blender", repo: "secret-life-of-ai" },
  "vela-works":                   { owner: "Binary-Blender", repo: "vela-works" },
  "red-flag-works":               { owner: "Binary-Blender", repo: "red-flag-works" },
  "split-screen-works":           { owner: "Binary-Blender", repo: "split-screen-works" },
  "soren-vael-works":             { owner: "Binary-Blender", repo: "soren-vael-works" },
  "mason-ryder-works":            { owner: "Binary-Blender", repo: "mason-ryder-works" },
  "brother-aldric-works":         { owner: "Binary-Blender", repo: "brother-aldric-works" },
  "nova-keras-works":             { owner: "Binary-Blender", repo: "nova-keras-works" },
  "maren-vale-works":             { owner: "Binary-Blender", repo: "maren-vale-works" },
  "dane-voss-works":              { owner: "Binary-Blender", repo: "dane-voss-works" },
  "seren-seiko-works":            { owner: "Binary-Blender", repo: "seren-seiko-works" },
  "lumen-cross-works":            { owner: "Binary-Blender", repo: "lumen-cross-works" },
  "harrison-works":               { owner: "Binary-Blender", repo: "harrison-works" },
  "aiwinwin-books":               { owner: "Binary-Blender", repo: "aiwinwin-books" },
  "algorithmic-arts-books":       { owner: "Binary-Blender", repo: "algorithmic-arts-books" },
  "algorithmic-arts-community":   { owner: "Binary-Blender", repo: "algorithmic-arts-community" },
};

const ALLOWED_ORIGINS = new Set([
  "https://net.binary-blender.com",
  "https://algorithmic-arts.binary-blender.com",
  "https://aiwinwin.binary-blender.com",
  "http://localhost:5173",
  "http://localhost:8788",
  "http://127.0.0.1:5173",
]);

// ─── Entry point ────────────────────────────────────────────────────────────

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (request.method === "OPTIONS") return preflight(request);
    const isComments = url.pathname.startsWith(COMMENTS_PREFIX);
    const isLikes    = url.pathname.startsWith(LIKES_PREFIX);
    const isRegister = url.pathname.startsWith(REGISTER_PREFIX);
    const isLinks    = url.pathname.startsWith(LINKS_PREFIX);
    const isExternal = url.pathname.startsWith(EXTERNAL_PREFIX);
    const isPublish  = url.pathname.startsWith(PUBLISH_PREFIX);
    const isFeed     = url.pathname.startsWith(FEED_PREFIX);
    const isDream    = url.pathname.startsWith(DREAM_PREFIX);
    const isAnimate  = url.pathname.startsWith(ANIMATE_PREFIX);
    const isSpeak    = url.pathname.startsWith(SPEAK_PREFIX);
    if (!isComments && !isLikes && !isRegister && !isLinks && !isExternal && !isPublish && !isFeed && !isDream && !isAnimate && !isSpeak) {
      return new Response("not found", { status: 404 });
    }

    const origin = request.headers.get("Origin");
    if (origin !== null && !ALLOWED_ORIGINS.has(origin)) {
      return jsonError(403, `forbidden origin: ${origin}`);
    }

    try {
      return withCors(await route(request, env, url), origin);
    } catch (e) {
      console.error("[aa-community] unhandled:", e);
      return withCors(jsonError(500, e instanceof Error ? e.message : String(e)), origin);
    }
  },
};

// ─── Routing ────────────────────────────────────────────────────────────────

async function route(request: Request, env: Env, url: URL): Promise<Response> {
  // ── /api/comments ────────────────────────────────────────────────
  if (url.pathname.startsWith(COMMENTS_PREFIX)) {
    const suffix = url.pathname.slice(COMMENTS_PREFIX.length);
    if (suffix === "/ping") {
      return new Response("pong", { status: 200, headers: { "Content-Type": "text/plain" } });
    }
    if (request.method === "GET"  && suffix === "") return listComments(env, url);
    if (request.method === "POST" && suffix === "") return postComment(request, env);
    return jsonError(404, `no route: ${request.method} /api/comments${suffix}`);
  }
  // ── /api/likes ──────────────────────────────────────────────────
  if (url.pathname.startsWith(LIKES_PREFIX)) {
    const suffix = url.pathname.slice(LIKES_PREFIX.length);
    if (request.method === "GET"  && suffix === "") return getLikes(env, url);
    if (request.method === "POST" && suffix === "") return toggleLike(request, env);
    return jsonError(404, `no route: ${request.method} /api/likes${suffix}`);
  }
  // ── /api/register ───────────────────────────────────────────────
  if (url.pathname.startsWith(REGISTER_PREFIX)) {
    const suffix = url.pathname.slice(REGISTER_PREFIX.length);
    if (request.method === "POST" && suffix === "") return registerCreator(request, env);
    return jsonError(404, `no route: ${request.method} /api/register${suffix}`);
  }
  // ── /api/external ───────────────────────────────────────────────
  if (url.pathname.startsWith(EXTERNAL_PREFIX)) {
    const suffix = url.pathname.slice(EXTERNAL_PREFIX.length);
    if (request.method === "GET" && suffix === "") return getExternal(env, url);
    return jsonError(404, `no route: ${request.method} /api/external${suffix}`);
  }
  // ── /api/links ──────────────────────────────────────────────────
  if (url.pathname.startsWith(LINKS_PREFIX)) {
    const suffix = url.pathname.slice(LINKS_PREFIX.length);
    if (request.method === "GET"    && suffix === "") return listLinks(env, url);
    if (request.method === "POST"   && suffix === "") return createLink(request, env);
    const delMatch = /^\/([^\/]+)$/.exec(suffix);
    if (request.method === "DELETE" && delMatch)      return deleteLink(request, env, delMatch[1]);
    return jsonError(404, `no route: ${request.method} /api/links${suffix}`);
  }
  // ── /api/publish ────────────────────────────────────────────────
  if (url.pathname.startsWith(PUBLISH_PREFIX)) {
    const suffix = url.pathname.slice(PUBLISH_PREFIX.length);
    if (request.method === "POST" && suffix === "") return publishPost(request, env);
    return jsonError(404, `no route: ${request.method} /api/publish${suffix}`);
  }
  // ── /api/feed ───────────────────────────────────────────────────
  if (url.pathname.startsWith(FEED_PREFIX)) {
    const suffix = url.pathname.slice(FEED_PREFIX.length);
    if (request.method === "GET" && suffix === "") return getFeed(env, url);
    return jsonError(404, `no route: ${request.method} /api/feed${suffix}`);
  }
  // ── /api/dream ──────────────────────────────────────────────────
  if (url.pathname.startsWith(DREAM_PREFIX)) {
    const suffix = url.pathname.slice(DREAM_PREFIX.length);
    if (request.method === "POST" && suffix === "") return dreamImage(request, env);
    if (request.method === "GET" && suffix === "/backends") return dreamBackends(env);
    return jsonError(404, `no route: ${request.method} /api/dream${suffix}`);
  }

  // ── /api/animate ────────────────────────────────────────────────
  if (url.pathname.startsWith(ANIMATE_PREFIX)) {
    const suffix = url.pathname.slice(ANIMATE_PREFIX.length);
    if (request.method === "POST" && suffix === "") return animateImage(request, env);
    if (request.method === "POST" && suffix === "/join") return joinClips(request, env);
    return jsonError(404, `no route: ${request.method} /api/animate${suffix}`);
  }

  // ── /api/speak ──────────────────────────────────────────────────
  if (url.pathname.startsWith(SPEAK_PREFIX)) {
    const suffix = url.pathname.slice(SPEAK_PREFIX.length);
    if (request.method === "POST" && suffix === "") return speakText(request, env);
    return jsonError(404, `no route: ${request.method} /api/speak${suffix}`);
  }
  return jsonError(404, `no route: ${request.method} ${url.pathname}`);
}

// ─── Cross-medium links ─────────────────────────────────────────────────────
//
// A link is a user-authored connection between two content items on the
// platform ("this reminded me of..."). Both endpoints must be community
// content items validated against the roster + their manifests.
//
// Storage (AA_LINKS):
//   link:<id>             → JSON  { id, from:{creator,content}, to:{creator,content},
//                                   note, sub, email, name, createdAt }
//   linkout:<F>:<id>      → id    (F = <fromCreator>/<fromContent>)
//   linkin:<T>:<id>       → id    (T = <toCreator>/<toContent>)
//
// id format: `<ms>-<random8>` — timestamp-prefixed so list() returns
// newest-last naturally, and we can slice to newest-first without an
// extra sort. Random suffix disambiguates same-ms creations.

// Link target: either a native Net content (creator+content) or an external URL.
interface NativeTarget   { creator: string; content: string; }
interface ExternalTarget { external: { url: string; title?: string; sourceName?: string; }; }
type LinkTarget = NativeTarget | ExternalTarget;

function isExternalTarget(t: LinkTarget): t is ExternalTarget {
  return typeof (t as ExternalTarget).external === "object" && (t as ExternalTarget).external !== null;
}

interface LinkRecord {
  id: string;
  from: NativeTarget;        // MVP: source is always native
  to:   LinkTarget;          // Target may be native OR external
  note: string;
  sub:  string;
  email: string;
  name: string;
  createdAt: string;
}

async function listLinks(env: Env, url: URL): Promise<Response> {
  const direction = url.searchParams.get("direction");
  const creator   = url.searchParams.get("creator");
  const content   = url.searchParams.get("content");
  if (direction !== "out" && direction !== "in") {
    return jsonError(400, "direction must be 'out' or 'in'");
  }
  if (!creator || !content) return jsonError(400, "creator and content required");

  const prefix = direction === "out"
    ? `linkout:${creator}/${content}:`
    : `linkin:${creator}/${content}:`;
  const listResp = await env.AA_LINKS.list({ prefix, limit: 500 });
  const ids = listResp.keys.map((k) => k.name.slice(prefix.length));
  // Read all link records in parallel
  const records = await Promise.all(ids.map((id) => env.AA_LINKS.get(`link:${id}`)));
  const links = records
    .map((r) => { try { return r ? JSON.parse(r) as LinkRecord : null; } catch { return null; } })
    .filter((r): r is LinkRecord => r !== null)
    .sort((a, b) => b.createdAt.localeCompare(a.createdAt));  // newest first

  // Redact identifying details to avoid exposing email — only the display
  // name and a short sub hash come out. sub-full is present only on the
  // record we later use to authorize deletion.
  const publicLinks = links.map((r) => ({
    id: r.id,
    from: r.from,
    to:   r.to,
    note: r.note,
    createdAt: r.createdAt,
    author: { name: r.name, subHash: r.sub.slice(-8) },
  }));
  return jsonOk({ links: publicLinks });
}

async function createLink(request: Request, env: Env): Promise<Response> {
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const p = payload as {
    googleIdToken?: string;
    from?: { creator?: string; content?: string };
    to?:   { creator?: string; content?: string; external?: { url?: string; title?: string; sourceName?: string } };
    note?: string;
  };
  if (typeof p.googleIdToken !== "string") return jsonError(400, "missing googleIdToken");
  if (!p.from || typeof p.from.creator !== "string" || typeof p.from.content !== "string") return jsonError(400, "missing/invalid 'from' target");
  const note = typeof p.note === "string" ? p.note.trim().slice(0, 500) : "";

  const identity = await verifyGoogleToken(p.googleIdToken, env);
  if (!identity) return jsonError(401, "invalid or expired Google token");

  // Validate source — always native
  const fromV = await validateCommunityTarget(p.from.creator, p.from.content);
  if ("error" in fromV) return jsonError(fromV.status ?? 400, `from: ${fromV.error}`);

  // Detect target shape — native (creator+content) or external ({url})
  let toResolved: LinkTarget;
  if (p.to && p.to.external && typeof p.to.external.url === "string") {
    // External target
    const raw = p.to.external.url.trim();
    let parsed: URL;
    try { parsed = new URL(raw); } catch { return jsonError(400, "to.external.url is not a valid URL"); }
    if (parsed.protocol !== "http:" && parsed.protocol !== "https:") return jsonError(400, "to.external.url must be http/https");
    const title      = typeof p.to.external.title      === "string" ? p.to.external.title.trim().slice(0, 200)      : "";
    const sourceName = typeof p.to.external.sourceName === "string" ? p.to.external.sourceName.trim().slice(0, 100) : "";
    toResolved = { external: { url: raw, ...(title ? { title } : {}), ...(sourceName ? { sourceName } : {}) } };
  } else if (p.to && typeof p.to.creator === "string" && typeof p.to.content === "string") {
    // Native target — validate
    if (p.from.creator === p.to.creator && p.from.content === p.to.content) {
      return jsonError(400, "can't link a content to itself");
    }
    const toV = await validateCommunityTarget(p.to.creator, p.to.content);
    if ("error" in toV) return jsonError(toV.status ?? 400, `to: ${toV.error}`);
    toResolved = { creator: p.to.creator, content: p.to.content };
  } else {
    return jsonError(400, "missing/invalid 'to' target — provide {creator, content} for native or {external:{url}} for external");
  }

  // Duplicate check: same author, same from, same normalized to → 409
  const outPrefix = `linkout:${p.from.creator}/${p.from.content}:`;
  const existing = await env.AA_LINKS.list({ prefix: outPrefix, limit: 500 });
  for (const key of existing.keys) {
    const id = key.name.slice(outPrefix.length);
    const rec = await env.AA_LINKS.get(`link:${id}`);
    if (!rec) continue;
    try {
      const r = JSON.parse(rec) as LinkRecord;
      if (r.sub !== identity.sub) continue;
      const same = isExternalTarget(toResolved) && isExternalTarget(r.to)
        ? r.to.external.url === toResolved.external.url
        : !isExternalTarget(toResolved) && !isExternalTarget(r.to)
          && r.to.creator === toResolved.creator && r.to.content === toResolved.content;
      if (same) return jsonError(409, "you already created this link");
    } catch { /* ignore */ }
  }

  const id = `${Date.now()}-${Math.random().toString(36).slice(2, 10)}`;
  const record: LinkRecord = {
    id,
    from: { creator: p.from.creator, content: p.from.content },
    to:   toResolved,
    note,
    sub:   identity.sub,
    email: identity.email,
    name:  identity.name,
    createdAt: new Date().toISOString(),
  };
  await env.AA_LINKS.put(`link:${id}`, JSON.stringify(record));
  await env.AA_LINKS.put(`linkout:${p.from.creator}/${p.from.content}:${id}`, id);
  // Reverse index only for native targets — external URLs have unbounded
  // namespace and no meaningful reverse query.
  if (!isExternalTarget(toResolved)) {
    await env.AA_LINKS.put(`linkin:${toResolved.creator}/${toResolved.content}:${id}`, id);
  }
  return jsonOk({ link: {
    id, from: record.from, to: record.to, note, createdAt: record.createdAt,
    author: { name: identity.name, subHash: identity.sub.slice(-8) },
  } });
}

async function deleteLink(request: Request, env: Env, linkId: string): Promise<Response> {
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const p = payload as { googleIdToken?: string };
  if (typeof p.googleIdToken !== "string") return jsonError(400, "missing googleIdToken");
  const identity = await verifyGoogleToken(p.googleIdToken, env);
  if (!identity) return jsonError(401, "invalid or expired Google token");

  const rec = await env.AA_LINKS.get(`link:${linkId}`);
  if (!rec) return jsonError(404, "link not found");
  let record: LinkRecord;
  try { record = JSON.parse(rec) as LinkRecord; }
  catch { return jsonError(500, "corrupt link record"); }
  if (record.sub !== identity.sub) return jsonError(403, "only the author can delete this link");

  await env.AA_LINKS.delete(`link:${linkId}`);
  await env.AA_LINKS.delete(`linkout:${record.from.creator}/${record.from.content}:${linkId}`);
  // Reverse index only exists for native targets — external targets skipped this on create.
  if (!isExternalTarget(record.to)) {
    await env.AA_LINKS.delete(`linkin:${record.to.creator}/${record.to.content}:${linkId}`);
  }
  return jsonOk({ deleted: linkId });
}

// ─── Register (self-serve creator onboarding) ───────────────────────────────
//
// POST /api/register { googleIdToken, repo }
//   where repo is "owner/name" (or a github.com URL we'll extract from)
//
// Flow:
//   1. Verify Google JWT — get the caller's identity
//   2. Fetch the repo's .algorithmic-arts.json via GitHub raw
//   3. Validate the manifest schema
//   4. GET the current creators.json + SHA from the index repo
//   5. Check slug uniqueness against the existing roster
//   6. Append the new creator with registeredBy + registeredAt
//   7. PUT the updated file back (as the platform bot)
//   8. Return the new creator record so the wizard can render success
//
// Manifest expected at <repo>/.algorithmic-arts.json:
//   {
//     "creator": {
//       "name":     "...",             // required
//       "slug":     "...",             // required, unique; [a-z0-9][a-z0-9-]{1,39}
//       "types":    ["author", ...],   // required; ⊂ VALID_CREATOR_TYPES
//       "bio":      "...",             // optional
//       "portrait": "path/in/repo",    // optional; converted to raw URL server-side
//       "register": "...",             // optional short subtitle
//       "epigraph": "..."              // optional single-quote line
//     }
//   }

interface CreatorManifest {
  name: string;
  slug: string;
  types: string[];
  bio?: string;
  portrait?: string;
  register?: string;
  epigraph?: string;
}

interface CreatorRecord extends CreatorManifest {
  repo: string;             // "owner/name"
  registeredBy: string;
  registeredAt: string;
}

async function registerCreator(request: Request, env: Env): Promise<Response> {
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const { googleIdToken, repo } = payload as { googleIdToken?: string; repo?: string };
  if (typeof googleIdToken !== "string") return jsonError(400, "missing googleIdToken");
  if (typeof repo !== "string" || repo.trim().length === 0) return jsonError(400, "missing repo");

  const identity = await verifyGoogleToken(googleIdToken, env);
  if (!identity) return jsonError(401, "invalid or expired Google token");

  // Normalize repo — accept full URL or owner/name
  let repoPath = repo.trim();
  const urlMatch = /github\.com\/([^\/]+\/[^\/#?\s]+)/.exec(repoPath);
  if (urlMatch) repoPath = urlMatch[1];
  repoPath = repoPath.replace(/\.git$/, "").replace(/^\/+|\/+$/g, "");
  if (!REPO_RE.test(repoPath)) return jsonError(400, `repo must be owner/name (got: ${repoPath.slice(0, 100)})`);
  const [owner, name] = repoPath.split("/");

  // Fetch the manifest — use HEAD (main or master, follows default branch)
  const manifestUrl = `https://raw.githubusercontent.com/${owner}/${name}/HEAD/.algorithmic-arts.json`;
  const mfResp = await fetch(manifestUrl);
  if (mfResp.status === 404) {
    return jsonError(404, `no .algorithmic-arts.json at root of ${repoPath} — add the manifest and try again`);
  }
  if (!mfResp.ok) {
    return jsonError(mfResp.status, `couldn't fetch manifest: HTTP ${mfResp.status}`);
  }
  let manifestJson: unknown;
  try { manifestJson = await mfResp.json(); }
  catch { return jsonError(400, ".algorithmic-arts.json is not valid JSON"); }
  const creatorRaw = (manifestJson as { creator?: unknown }).creator;
  if (!creatorRaw || typeof creatorRaw !== "object") {
    return jsonError(400, "manifest missing top-level `creator` object");
  }
  const validation = validateCreator(creatorRaw as Record<string, unknown>);
  if ("error" in validation) return jsonError(400, validation.error);
  const creator = validation.value;

  // Fetch current creators.json + SHA
  const idxResp = await ghFetch(env, `https://api.github.com/repos/${INDEX_REPO_OWNER}/${INDEX_REPO_NAME}/contents/${INDEX_FILE_PATH}`);
  if (!idxResp.ok) return jsonError(500, `couldn't read the index: HTTP ${idxResp.status}`);
  const idxFile = await idxResp.json() as { content: string; sha: string; encoding: string };
  if (idxFile.encoding !== "base64") return jsonError(500, `index file has unexpected encoding: ${idxFile.encoding}`);
  const idxContent = atob(idxFile.content.replace(/\n/g, ""));
  let roster: CreatorRecord[];
  try { roster = JSON.parse(idxContent) as CreatorRecord[]; }
  catch { return jsonError(500, "index file is not valid JSON"); }

  // Slug uniqueness
  if (roster.some((c) => c.slug === creator.slug)) {
    return jsonError(409, `slug "${creator.slug}" is already registered — pick a different slug in your manifest`);
  }
  // Also prevent double-registering the same repo
  if (roster.some((c) => c.repo === repoPath)) {
    return jsonError(409, `repo ${repoPath} is already registered`);
  }

  // Convert relative portrait path to raw URL
  if (creator.portrait && !/^https?:\/\//.test(creator.portrait)) {
    creator.portrait = `https://raw.githubusercontent.com/${owner}/${name}/HEAD/${creator.portrait.replace(/^\/+/, "")}`;
  }

  const now = new Date(mfResp.headers.get("date") ?? "").toISOString();
  const newRecord: CreatorRecord = {
    ...creator,
    repo: repoPath,
    registeredBy: identity.email,
    registeredAt: now === "Invalid Date" ? "" : now,
  };
  roster.push(newRecord);

  // Commit the update
  const newContent = btoa(JSON.stringify(roster, null, 2) + "\n");
  const putResp = await ghFetch(env, `https://api.github.com/repos/${INDEX_REPO_OWNER}/${INDEX_REPO_NAME}/contents/${INDEX_FILE_PATH}`, {
    method: "PUT",
    body: JSON.stringify({
      message: `Register ${creator.slug} (${creator.name})\n\nvia /create by ${identity.email}`,
      content: newContent,
      sha: idxFile.sha,
    }),
  });
  if (!putResp.ok) return passUpstreamError(putResp);

  return jsonOk({ creator: newRecord, rosterSize: roster.length });
}

function validateCreator(raw: Record<string, unknown>): { error: string } | { value: CreatorManifest } {
  const name = raw.name;
  const slug = raw.slug;
  const types = raw.types;
  if (typeof name !== "string" || name.trim().length === 0) return { error: "creator.name is required" };
  if (typeof slug !== "string" || !SLUG_RE.test(slug))       return { error: "creator.slug must match [a-z0-9][a-z0-9-]{1,39}" };
  if (!Array.isArray(types) || types.length === 0)           return { error: "creator.types must be a non-empty array" };
  for (const t of types) {
    if (typeof t !== "string" || !VALID_CREATOR_TYPES.has(t)) {
      return { error: `unknown creator type "${t}" — valid: ${[...VALID_CREATOR_TYPES].join(", ")}` };
    }
  }
  const bio      = typeof raw.bio      === "string" ? raw.bio      : undefined;
  const portrait = typeof raw.portrait === "string" ? raw.portrait : undefined;
  const register = typeof raw.register === "string" ? raw.register : undefined;
  const epigraph = typeof raw.epigraph === "string" ? raw.epigraph : undefined;
  return {
    value: {
      name: name.trim().slice(0, 120),
      slug,
      types,
      ...(bio      ? { bio:      bio.trim().slice(0, 800) }      : {}),
      ...(portrait ? { portrait: portrait.trim() }               : {}),
      ...(register ? { register: register.trim().slice(0, 120) } : {}),
      ...(epigraph ? { epigraph: epigraph.trim().slice(0, 240) } : {}),
    },
  };
}

// ─── Likes (KV-backed) ──────────────────────────────────────────────────────
//
// Storage:
//   like:<content>:<issue>:<sub>   → epoch ms of the like (presence == liked)
//   count:<content>:<issue>        → total count as a string
//
// Read GET /api/likes?content=X&issue=N[&sub=Y] returns {count, liked}
// where `liked` is present only if a sub was supplied. This lets the
// frontend show the count to anonymous readers and highlight the button
// for the signed-in user in one round trip.
//
// Toggle POST /api/likes {googleIdToken, content, issue} flips the state
// and returns the new {count, liked}. KV writes are eventually consistent
// but per-key ordering is preserved.

async function getLikes(env: Env, url: URL): Promise<Response> {
  const kp = await resolveKeyPrefixFromUrl(env, url);
  if ("error" in kp) return jsonError(kp.status ?? 400, kp.error);
  const sub = url.searchParams.get("sub");

  const countKey = `count:${kp.keyPrefix}`;
  const countStr = await env.AA_LIKES.get(countKey);
  const count = countStr ? Math.max(0, parseInt(countStr, 10)) : 0;

  const payload: { count: number; liked?: boolean } = { count };
  if (sub && sub.length > 0) {
    const likeKey = `like:${kp.keyPrefix}:${sub}`;
    const has = await env.AA_LIKES.get(likeKey);
    payload.liked = has !== null;
  }
  return jsonOk(payload);
}

async function toggleLike(request: Request, env: Env): Promise<Response> {
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const { googleIdToken } = payload as { googleIdToken?: string };
  if (typeof googleIdToken !== "string") return jsonError(400, "missing googleIdToken");

  const identity = await verifyGoogleToken(googleIdToken, env);
  if (!identity) return jsonError(401, "invalid or expired Google token");

  const kp = await resolveKeyPrefixFromBody(env, payload as Record<string, unknown>);
  if ("error" in kp) return jsonError(kp.status ?? 400, kp.error);

  const likeKey  = `like:${kp.keyPrefix}:${identity.sub}`;
  const countKey = `count:${kp.keyPrefix}`;

  const existing = await env.AA_LIKES.get(likeKey);
  let count = Number((await env.AA_LIKES.get(countKey)) ?? "0") || 0;

  if (existing !== null) {
    await env.AA_LIKES.delete(likeKey);
    count = Math.max(0, count - 1);
    await env.AA_LIKES.put(countKey, String(count));
    return jsonOk({ count, liked: false });
  } else {
    await env.AA_LIKES.put(likeKey, String(Date.now()));
    count = count + 1;
    await env.AA_LIKES.put(countKey, String(count));
    return jsonOk({ count, liked: true });
  }
}

// ─── Target resolution (studio vs community) ────────────────────────────────
//
// Two shapes converge here:
//   1. Studio hardcoded — {content, issue} where content ∈ REPO_ALLOWLIST
//      and issue is a specific pre-created GitHub Issue number. Legacy.
//   2. Community — {creator, contentSlug} where creator is a registered
//      slug from the central roster and contentSlug is a slug that must
//      appear in that creator's manifest.content[]. The GitHub issue is
//      resolved by label (content:<contentSlug>); lazy-created on first
//      comment POST.
//
// KV key namespaces are kept distinct so studio and community targets
// never collide even if slugs happen to match:
//   studio:    <content>:<issue>
//   community: community/<creator>/<contentSlug>

interface ResolvedTarget {
  owner: string;
  repo: string;
  /** null in community mode when no issue exists yet + we're not creating */
  issue: number | null;
  /** Content title for empty-thread rendering (community only) */
  contentTitle?: string;
}

interface ResolveError { error: string; status?: number; }

async function resolveFromUrl(env: Env, url: URL, createIfMissing: boolean): Promise<ResolvedTarget | ResolveError> {
  const contentKey  = url.searchParams.get("content");
  const issueParam  = url.searchParams.get("issue");
  const creator     = url.searchParams.get("creator");
  const contentSlug = url.searchParams.get("contentSlug");

  if (creator && contentSlug) {
    return resolveCommunity(env, creator, contentSlug, createIfMissing);
  }
  if (contentKey && issueParam) {
    return resolveStudio(contentKey, Number(issueParam));
  }
  return { error: "provide either (content, issue) or (creator, contentSlug)" };
}

async function resolveFromBody(env: Env, body: Record<string, unknown>, createIfMissing: boolean): Promise<ResolvedTarget | ResolveError> {
  const contentKey  = typeof body.content === "string" ? body.content : undefined;
  const issueNum    = typeof body.issue === "number" ? body.issue : undefined;
  const creator     = typeof body.creator === "string" ? body.creator : undefined;
  const contentSlug = typeof body.contentSlug === "string" ? body.contentSlug : undefined;

  if (creator && contentSlug) {
    return resolveCommunity(env, creator, contentSlug, createIfMissing);
  }
  if (contentKey && typeof issueNum === "number") {
    return resolveStudio(contentKey, issueNum);
  }
  return { error: "provide either (content, issue) or (creator, contentSlug)" };
}

function resolveStudio(contentKey: string, issue: number): ResolvedTarget | ResolveError {
  const repoRef = REPO_ALLOWLIST[contentKey];
  if (!repoRef) return { error: `unknown content slug: ${contentKey}`, status: 403 };
  if (!Number.isFinite(issue) || issue < 1) return { error: "issue must be a positive integer" };
  return { owner: repoRef.owner, repo: repoRef.repo, issue };
}

async function resolveCommunity(env: Env, creatorSlug: string, contentSlug: string, createIfMissing: boolean): Promise<ResolvedTarget | ResolveError> {
  const roster = await fetchRoster();
  if (!roster) return { error: "couldn't load the roster", status: 502 };
  const c = roster.find((x) => x.slug === creatorSlug);
  if (!c) return { error: `no creator with slug: ${creatorSlug}`, status: 404 };

  const [owner, repo] = c.repo.split("/");
  const manifest = await fetchManifest(c.repo);
  if (!manifest) return { error: `couldn't load manifest for ${c.repo}`, status: 502 };
  const content = (Array.isArray(manifest.content) ? manifest.content : []) as Array<{ slug?: string; title?: string }>;
  const item = content.find((i) => i.slug === contentSlug);
  if (!item) return { error: `no content "${contentSlug}" in ${c.repo}`, status: 404 };

  const label = `content:${contentSlug}`;
  const existing = await findContentIssue(env, owner, repo, label);
  if (existing !== null) {
    return { owner, repo, issue: existing, contentTitle: item.title ?? contentSlug };
  }
  if (!createIfMissing) {
    return { owner, repo, issue: null, contentTitle: item.title ?? contentSlug };
  }
  const created = await createContentIssue(env, owner, repo, contentSlug, item.title ?? contentSlug, creatorSlug);
  return { owner, repo, issue: created, contentTitle: item.title ?? contentSlug };
}

async function resolveKeyPrefixFromUrl(_env: Env, url: URL): Promise<{ keyPrefix: string } | ResolveError> {
  const contentKey  = url.searchParams.get("content");
  const issueParam  = url.searchParams.get("issue");
  const creator     = url.searchParams.get("creator");
  const contentSlug = url.searchParams.get("contentSlug");
  if (creator && contentSlug) {
    const validated = await validateCommunityTarget(creator, contentSlug);
    if ("error" in validated) return validated;
    return { keyPrefix: `community/${creator}/${contentSlug}` };
  }
  if (contentKey && issueParam) {
    const issue = Number(issueParam);
    if (!REPO_ALLOWLIST[contentKey]) return { error: `unknown content slug: ${contentKey}`, status: 403 };
    if (!Number.isFinite(issue) || issue < 1) return { error: "issue must be a positive integer" };
    return { keyPrefix: `${contentKey}:${issue}` };
  }
  return { error: "provide either (content, issue) or (creator, contentSlug)" };
}

async function resolveKeyPrefixFromBody(_env: Env, body: Record<string, unknown>): Promise<{ keyPrefix: string } | ResolveError> {
  const contentKey  = typeof body.content === "string" ? body.content : undefined;
  const issueNum    = typeof body.issue === "number" ? body.issue : undefined;
  const creator     = typeof body.creator === "string" ? body.creator : undefined;
  const contentSlug = typeof body.contentSlug === "string" ? body.contentSlug : undefined;
  if (creator && contentSlug) {
    const validated = await validateCommunityTarget(creator, contentSlug);
    if ("error" in validated) return validated;
    return { keyPrefix: `community/${creator}/${contentSlug}` };
  }
  if (contentKey && typeof issueNum === "number") {
    if (!REPO_ALLOWLIST[contentKey]) return { error: `unknown content slug: ${contentKey}`, status: 403 };
    return { keyPrefix: `${contentKey}:${issueNum}` };
  }
  return { error: "provide either (content, issue) or (creator, contentSlug)" };
}

async function validateCommunityTarget(creatorSlug: string, contentSlug: string): Promise<{ repo: string; title: string } | ResolveError> {
  const roster = await fetchRoster();
  if (!roster) return { error: "couldn't load the roster", status: 502 };
  const c = roster.find((x) => x.slug === creatorSlug);
  if (!c) return { error: `no creator with slug: ${creatorSlug}`, status: 404 };
  const manifest = await fetchManifest(c.repo);
  if (!manifest) return { error: `couldn't load manifest for ${c.repo}`, status: 502 };
  const content = (Array.isArray(manifest.content) ? manifest.content : []) as Array<{ slug?: string; title?: string }>;
  const item = content.find((i) => i.slug === contentSlug);
  if (!item) return { error: `no content "${contentSlug}" in ${c.repo}`, status: 404 };
  return { repo: c.repo, title: item.title ?? contentSlug };
}

// ─── Helpers for community resolution ──────────────────────────────────────

interface CachedRoster { fetchedAt: number; data: CreatorRecord[]; }
let rosterCache: CachedRoster | null = null;
const ROSTER_CACHE_MS = 60_000;

async function fetchRoster(): Promise<CreatorRecord[] | null> {
  if (rosterCache && Date.now() - rosterCache.fetchedAt < ROSTER_CACHE_MS) {
    return rosterCache.data;
  }
  const resp = await fetch(`https://raw.githubusercontent.com/${INDEX_REPO_OWNER}/${INDEX_REPO_NAME}/HEAD/${INDEX_FILE_PATH}?t=${Date.now()}`);
  if (!resp.ok) return null;
  try {
    const data = await resp.json() as CreatorRecord[];
    rosterCache = { fetchedAt: Date.now(), data };
    return data;
  } catch { return null; }
}

async function fetchManifest(repoPath: string): Promise<{ content?: unknown[] } | null> {
  const resp = await fetch(`https://raw.githubusercontent.com/${repoPath}/HEAD/.algorithmic-arts.json?t=${Date.now()}`);
  if (!resp.ok) return null;
  try { return await resp.json() as { content?: unknown[] }; }
  catch { return null; }
}

async function findContentIssue(env: Env, owner: string, repo: string, label: string): Promise<number | null> {
  const resp = await ghFetch(env, `https://api.github.com/repos/${owner}/${repo}/issues?labels=${encodeURIComponent(label)}&state=all&per_page=1`);
  if (!resp.ok) return null;
  const issues = await resp.json() as Array<{ number: number; pull_request?: unknown }>;
  const notPr = issues.find((i) => !i.pull_request);
  return notPr ? notPr.number : null;
}

async function createContentIssue(env: Env, owner: string, repo: string, contentSlug: string, title: string, creatorSlug: string): Promise<number> {
  const url = `https://net.binary-blender.com/creators/${encodeURIComponent(creatorSlug)}/${encodeURIComponent(contentSlug)}`;
  const resp = await ghFetch(env, `https://api.github.com/repos/${owner}/${repo}/issues`, {
    method: "POST",
    body: JSON.stringify({
      title: `Comments — ${title.slice(0, 200)}`,
      body:  `Comment thread for **${title}** at ${url}. Any comment posted there is added here as a reply, attributed to the Google user who posted it. Comment directly on GitHub if you prefer — same thread.`,
      labels: ["comments", `content:${contentSlug}`],
    }),
  });
  if (!resp.ok) {
    const text = await resp.text();
    throw new Error(`couldn't create content issue: HTTP ${resp.status} — ${text.slice(0, 300)}`);
  }
  const created = await resp.json() as { number: number };
  return created.number;
}

// ─── Read path (unauthenticated) ────────────────────────────────────────────

async function listComments(env: Env, url: URL): Promise<Response> {
  const target = await resolveFromUrl(env, url, /*createIfMissing*/ false);
  if ("error" in target) return jsonError(target.status ?? 400, target.error);

  // Community content with no issue yet — return an empty thread so the
  // UI can render "no comments yet, be first" without a round trip that
  // creates a stub issue on the creator's repo.
  if (target.issue === null) {
    return jsonOk({
      thread: {
        number: 0,
        title:  target.contentTitle ?? "",
        body:   "",
        createdAt: "",
        updatedAt: "",
        repoOwner: target.owner,
        repoName:  target.repo,
        htmlUrl:   `https://github.com/${target.owner}/${target.repo}`,
        replies:   [],
      },
    });
  }

  const [issueResp, commentsResp] = await Promise.all([
    ghFetch(env, `https://api.github.com/repos/${target.owner}/${target.repo}/issues/${target.issue}`),
    ghFetch(env, `https://api.github.com/repos/${target.owner}/${target.repo}/issues/${target.issue}/comments?per_page=100`),
  ]);
  if (!issueResp.ok)    return passUpstreamError(issueResp);
  if (!commentsResp.ok) return passUpstreamError(commentsResp);
  const iss = await issueResp.json() as {
    number: number; title: string; body: string | null;
    created_at: string; updated_at: string;
  };
  const comments = await commentsResp.json() as Array<{
    id: number; body: string | null;
    created_at: string; updated_at: string;
  }>;
  return jsonOk({
    thread: {
      number: iss.number,
      title:  iss.title,
      body:   iss.body ?? "",
      createdAt: iss.created_at,
      updatedAt: iss.updated_at,
      repoOwner: target.owner,
      repoName:  target.repo,
      htmlUrl:   `https://github.com/${target.owner}/${target.repo}/issues/${iss.number}`,
      replies:   comments.map((c) => ({
        id: c.id,
        body: c.body ?? "",
        createdAt: c.created_at,
        updatedAt: c.updated_at,
      })),
    },
  });
}

// ─── Write path (Google JWT required) ───────────────────────────────────────

async function postComment(request: Request, env: Env): Promise<Response> {
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const { googleIdToken, body } = payload as { googleIdToken?: string; body?: string };
  if (typeof googleIdToken !== "string") return jsonError(400, "missing googleIdToken");
  if (typeof body !== "string" || body.trim().length === 0) return jsonError(400, "missing body");
  if (body.length > 5000) return jsonError(413, "comment too long (max 5000)");

  const identity = await verifyGoogleToken(googleIdToken, env);
  if (!identity) return jsonError(401, "invalid or expired Google token");

  const target = await resolveFromBody(env, payload as Record<string, unknown>, /*createIfMissing*/ true);
  if ("error" in target) return jsonError(target.status ?? 400, target.error);
  if (target.issue === null) return jsonError(500, "issue resolution failed");

  const commentBody = attributedBody(identity, body);
  const ghResp = await ghFetch(env, `https://api.github.com/repos/${target.owner}/${target.repo}/issues/${target.issue}/comments`, {
    method: "POST",
    body: JSON.stringify({ body: commentBody }),
  });
  if (!ghResp.ok) return passUpstreamError(ghResp);
  const created = await ghResp.json() as { id: number; html_url: string; created_at: string; body: string };
  return jsonOk({
    id: created.id,
    htmlUrl: created.html_url,
    createdAt: created.created_at,
    body: created.body,
    issue: target.issue,
  });
}

// ─── External content sources (RSS / YouTube / etc.) ───────────────────────
//
// Aggregates content from platforms the creator's already on. Fetched
// server-side (bypasses CORS, hides API keys, caches aggressively) and
// returned in a normalized shape the frontend renders type-agnostic.
//
// Normalized shape:
//   {
//     type: "rss" | "youtube-channel" | "spotify-artist",
//     sourceName: "…",              — human-readable name of the feed/channel
//     sourceUrl:  "…",              — canonical link back to the source
//     items: [
//       { title, url, publishedAt, thumbnail?, description? }
//     ]
//   }
//
// Cache: keyed by type + source id. TTL 15 min via KV expirationTtl.

interface NormalizedExternal {
  type: string;
  sourceName: string;
  sourceUrl: string;
  items: Array<{
    title: string;
    url: string;
    publishedAt: string;
    thumbnail?: string;
    description?: string;
  }>;
}

async function getExternal(env: Env, url: URL): Promise<Response> {
  const type = url.searchParams.get("type");
  if (type === "rss")              return getRssFeed(env, url);
  if (type === "bluesky")          return getBlueskyFeed(env, url);
  if (type === "youtube-channel")  return getYoutubeChannel(env, url);
  if (type === "spotify-artist")   return getSpotifyArtist(env, url);
  return jsonError(400, `unsupported type "${type}" — supported: rss, bluesky, youtube-channel, spotify-artist`);
}

async function getRssFeed(env: Env, url: URL): Promise<Response> {
  const feedUrl = url.searchParams.get("url");
  if (!feedUrl) return jsonError(400, "url parameter required");
  let parsed: URL;
  try { parsed = new URL(feedUrl); } catch { return jsonError(400, "url is not a valid URL"); }
  if (parsed.protocol !== "http:" && parsed.protocol !== "https:") {
    return jsonError(400, "url must be http or https");
  }

  const cacheKey = `rss:${feedUrl}`;
  const cached = await env.AA_EXTERNAL.get(cacheKey);
  if (cached) {
    try { return jsonOk(JSON.parse(cached)); }
    catch { /* fall through to refetch */ }
  }

  const resp = await fetch(feedUrl, {
    headers: {
      "User-Agent": "net.binary-blender.com feed aggregator",
      "Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml, */*",
    },
    cf: { cacheTtl: 60 },
  });
  if (!resp.ok) return jsonError(resp.status, `feed fetch failed: HTTP ${resp.status}`);
  const xml = await resp.text();
  const normalized = parseFeed(xml, feedUrl);
  await env.AA_EXTERNAL.put(cacheKey, JSON.stringify(normalized), { expirationTtl: 900 });
  return jsonOk(normalized);
}

// ── Bluesky (AT Protocol public API) ────────────────────────────────────────
// No auth required for reads. Endpoint: app.bsky.feed.getAuthorFeed with an
// actor handle. Feed items are posts; we normalize the first 200 chars of
// post.record.text as the "title" since Bluesky posts don't have titles.

async function getBlueskyFeed(env: Env, url: URL): Promise<Response> {
  const handle = url.searchParams.get("handle");
  if (!handle) return jsonError(400, "handle parameter required");
  const cleanHandle = handle.replace(/^@/, "").trim().toLowerCase();

  const cacheKey = `bluesky:${cleanHandle}`;
  const cached = await env.AA_EXTERNAL.get(cacheKey);
  if (cached) { try { return jsonOk(JSON.parse(cached)); } catch { /* refetch */ } }

  const apiUrl = `https://public.api.bsky.app/xrpc/app.bsky.feed.getAuthorFeed?actor=${encodeURIComponent(cleanHandle)}&limit=20`;
  const resp = await fetch(apiUrl, { headers: { "Accept": "application/json" } });
  if (!resp.ok) return jsonError(resp.status, `Bluesky fetch failed: HTTP ${resp.status}`);
  interface BskyEntry {
    post: {
      uri: string;
      indexedAt: string;
      record?: { text?: string; createdAt?: string };
      embed?: {
        images?: Array<{ thumb?: string; fullsize?: string; alt?: string }>;
        media?:  { images?: Array<{ thumb?: string; fullsize?: string }> };
        external?: { thumb?: string; title?: string; description?: string };
      };
      author?: { handle?: string; displayName?: string };
    };
  }
  const data = await resp.json() as { feed?: BskyEntry[] };

  const items: NormalizedExternal["items"] = (data.feed || [])
    .filter((e) => e.post && e.post.uri)
    .map((e) => {
      const post = e.post;
      const rkey = post.uri.split("/").pop() ?? "";
      const webUrl = `https://bsky.app/profile/${cleanHandle}/post/${rkey}`;
      const text = (post.record?.text ?? "").trim();
      const title = text ? text.slice(0, 140) + (text.length > 140 ? "…" : "") : "(post without text)";
      const thumb =
        post.embed?.images?.[0]?.thumb ??
        post.embed?.media?.images?.[0]?.thumb ??
        post.embed?.external?.thumb ??
        "";
      const description = text.length > 140 ? text : "";
      return {
        title,
        url: webUrl,
        publishedAt: normalizeDate(post.record?.createdAt ?? post.indexedAt ?? ""),
        ...(thumb        ? { thumbnail: thumb } : {}),
        ...(description  ? { description: description.slice(0, 240) } : {}),
      };
    })
    .slice(0, 20);

  // Try to pull the display name from the first post's author
  const displayName = (data.feed?.[0]?.post?.author?.displayName || cleanHandle);
  const normalized: NormalizedExternal = {
    type: "bluesky",
    sourceName: displayName,
    sourceUrl: `https://bsky.app/profile/${cleanHandle}`,
    items,
  };
  await env.AA_EXTERNAL.put(cacheKey, JSON.stringify(normalized), { expirationTtl: 900 });
  return jsonOk(normalized);
}

// ── YouTube channel (Data API v3) ───────────────────────────────────────────
// Requires a YouTube API key in worker secrets. If unset, this route returns
// 503 with a clear message. Quota cost per listing: ~100 units. Free tier is
// 10 K/day; combined with a 15-min KV cache, hundreds of channels fit.

async function getYoutubeChannel(env: Env, url: URL): Promise<Response> {
  const channelId = url.searchParams.get("id");
  if (!channelId) return jsonError(400, "id parameter required (YouTube channel ID, e.g. UCxxxxxxxxxxxxxxxxxxxxxx)");
  if (!env.YOUTUBE_API_KEY) return jsonError(503, "YouTube support is not configured on this deployment (missing YOUTUBE_API_KEY)");

  const cacheKey = `youtube-channel:${channelId}`;
  const cached = await env.AA_EXTERNAL.get(cacheKey);
  if (cached) { try { return jsonOk(JSON.parse(cached)); } catch { /* refetch */ } }

  const apiUrl =
    `https://www.googleapis.com/youtube/v3/search` +
    `?part=snippet&channelId=${encodeURIComponent(channelId)}` +
    `&order=date&maxResults=20&type=video&key=${encodeURIComponent(env.YOUTUBE_API_KEY)}`;
  const resp = await fetch(apiUrl, { headers: { "Accept": "application/json" } });
  if (!resp.ok) {
    const text = await resp.text();
    return jsonError(resp.status, `YouTube fetch failed: HTTP ${resp.status} — ${text.slice(0, 300)}`);
  }
  interface YtItem {
    id: { videoId?: string };
    snippet: {
      title: string;
      description?: string;
      publishedAt: string;
      channelTitle?: string;
      thumbnails?: { default?: { url: string }; medium?: { url: string }; high?: { url: string } };
    };
  }
  const data = await resp.json() as { items?: YtItem[] };

  const items: NormalizedExternal["items"] = (data.items || [])
    .filter((i) => i.id.videoId)
    .map((i) => ({
      title: i.snippet.title,
      url:   `https://youtube.com/watch?v=${i.id.videoId}`,
      publishedAt: normalizeDate(i.snippet.publishedAt),
      ...(i.snippet.thumbnails?.medium?.url ? { thumbnail: i.snippet.thumbnails.medium.url } : {}),
      ...(i.snippet.description ? { description: htmlToText(i.snippet.description).slice(0, 240) } : {}),
    }))
    .slice(0, 20);

  const channelName = data.items?.[0]?.snippet?.channelTitle || channelId;
  const normalized: NormalizedExternal = {
    type: "youtube-channel",
    sourceName: channelName,
    sourceUrl: `https://youtube.com/channel/${channelId}`,
    items,
  };
  await env.AA_EXTERNAL.put(cacheKey, JSON.stringify(normalized), { expirationTtl: 900 });
  return jsonOk(normalized);
}

// ── Spotify artist (Client Credentials flow) ────────────────────────────────
// Needs a Spotify Developer app registered; client ID + secret in worker
// secrets. Client credentials flow gets a bearer token for public data
// (albums, top tracks, artist metadata). Token is ~1h; cached in KV.

async function getSpotifyToken(env: Env): Promise<string | null> {
  if (!env.SPOTIFY_CLIENT_ID || !env.SPOTIFY_CLIENT_SECRET) return null;
  const cached = await env.AA_EXTERNAL.get("spotify:token");
  if (cached) return cached;
  const basic = btoa(`${env.SPOTIFY_CLIENT_ID}:${env.SPOTIFY_CLIENT_SECRET}`);
  const resp = await fetch("https://accounts.spotify.com/api/token", {
    method: "POST",
    headers: {
      "Authorization": `Basic ${basic}`,
      "Content-Type":  "application/x-www-form-urlencoded",
    },
    body: "grant_type=client_credentials",
  });
  if (!resp.ok) return null;
  const data = await resp.json() as { access_token: string; expires_in: number };
  await env.AA_EXTERNAL.put("spotify:token", data.access_token, {
    expirationTtl: Math.max(60, data.expires_in - 60),  // refresh 1 min before real expiry
  });
  return data.access_token;
}

async function getSpotifyArtist(env: Env, url: URL): Promise<Response> {
  const artistId = url.searchParams.get("id");
  if (!artistId) return jsonError(400, "id parameter required (Spotify artist ID)");
  if (!env.SPOTIFY_CLIENT_ID || !env.SPOTIFY_CLIENT_SECRET) {
    return jsonError(503, "Spotify support is not configured on this deployment (missing SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET)");
  }

  const cacheKey = `spotify-artist:${artistId}`;
  const cached = await env.AA_EXTERNAL.get(cacheKey);
  if (cached) { try { return jsonOk(JSON.parse(cached)); } catch { /* refetch */ } }

  const token = await getSpotifyToken(env);
  if (!token) return jsonError(502, "couldn't obtain Spotify access token");

  const authH = { "Authorization": `Bearer ${token}`, "Accept": "application/json" };
  const [artistResp, albumsResp] = await Promise.all([
    fetch(`https://api.spotify.com/v1/artists/${encodeURIComponent(artistId)}`, { headers: authH }),
    fetch(`https://api.spotify.com/v1/artists/${encodeURIComponent(artistId)}/albums?limit=20&include_groups=album,single`, { headers: authH }),
  ]);
  if (!artistResp.ok) return jsonError(artistResp.status, `Spotify artist fetch failed: HTTP ${artistResp.status}`);
  if (!albumsResp.ok) return jsonError(albumsResp.status, `Spotify albums fetch failed: HTTP ${albumsResp.status}`);
  interface SpArtist { name: string; external_urls?: { spotify?: string }; images?: Array<{ url: string }>; }
  interface SpAlbum {
    name: string;
    album_type: string;
    total_tracks: number;
    release_date: string;
    external_urls?: { spotify?: string };
    images?: Array<{ url: string }>;
  }
  const artist = await artistResp.json() as SpArtist;
  const albums = await albumsResp.json() as { items?: SpAlbum[] };

  const items: NormalizedExternal["items"] = (albums.items || []).map((a) => ({
    title: a.name,
    url:   a.external_urls?.spotify || `https://open.spotify.com/artist/${artistId}`,
    publishedAt: normalizeDate(a.release_date),
    ...(a.images?.[0]?.url ? { thumbnail: a.images[0].url } : {}),
    description: `${a.album_type} · ${a.total_tracks} track${a.total_tracks === 1 ? "" : "s"}`,
  }));

  const normalized: NormalizedExternal = {
    type: "spotify-artist",
    sourceName: artist.name,
    sourceUrl:  artist.external_urls?.spotify || `https://open.spotify.com/artist/${artistId}`,
    items,
  };
  await env.AA_EXTERNAL.put(cacheKey, JSON.stringify(normalized), { expirationTtl: 900 });
  return jsonOk(normalized);
}

// ── Feed parser — handles RSS 2.0 and Atom ──────────────────────────────────
// Uses regex extraction rather than DOM parsing. Works because feeds are
// well-defined enough that greedy nesting isn't a real problem; the trade-off
// is that we won't handle deeply malformed feeds. Acceptable for a public
// aggregator — malformed feeds surface as no-items rather than crashes.

function parseFeed(xml: string, sourceUrl: string): NormalizedExternal {
  const isAtom = /<feed\b[^>]*xmlns=["']http:\/\/www\.w3\.org\/2005\/Atom["']/.test(xml) ||
                 /<feed\b[^>]*>/.test(xml) && !/<rss\b/.test(xml);

  if (isAtom) return parseAtom(xml, sourceUrl);
  return parseRss20(xml, sourceUrl);
}

function parseRss20(xml: string, sourceUrl: string): NormalizedExternal {
  const channelMatch = xml.match(/<channel\b[^>]*>([\s\S]*?)<\/channel>/i);
  const channelBody = channelMatch ? channelMatch[1] : xml;

  const feedTitle = firstTag(channelBody.replace(/<item\b[\s\S]*/i, ""), "title") || sourceUrl;
  const feedLink  = firstTag(channelBody.replace(/<item\b[\s\S]*/i, ""), "link")  || sourceUrl;

  const items: NormalizedExternal["items"] = [];
  const itemRegex = /<item\b[^>]*>([\s\S]*?)<\/item>/gi;
  let m: RegExpExecArray | null;
  while ((m = itemRegex.exec(xml)) !== null) {
    const body = m[1];
    const title = firstTag(body, "title");
    const link  = firstTag(body, "link");
    const desc  = firstTag(body, "description");
    const pub   = firstTag(body, "pubDate") || firstTag(body, "dc:date");
    const thumb = extractThumbnail(body);
    if (!title || !link) continue;
    items.push({
      title:       decodeEntities(title.trim()),
      url:         decodeEntities(link.trim()),
      publishedAt: normalizeDate(pub),
      ...(desc  ? { description: htmlToText(desc).slice(0, 240) } : {}),
      ...(thumb ? { thumbnail: thumb } : {}),
    });
    if (items.length >= 20) break;
  }
  return {
    type: "rss",
    sourceName: decodeEntities(feedTitle.trim()),
    sourceUrl:  decodeEntities(feedLink.trim()) || sourceUrl,
    items,
  };
}

function parseAtom(xml: string, sourceUrl: string): NormalizedExternal {
  const feedHead = xml.replace(/<entry\b[\s\S]*/i, "");
  const feedTitle = firstTag(feedHead, "title") || sourceUrl;
  // Atom <link href="…" rel="alternate" /> — pick the first alternate-or-plain
  const feedLinkMatch = feedHead.match(/<link\b([^>]*)\/?>/i);
  const feedLinkAttr  = feedLinkMatch ? feedLinkMatch[1] : "";
  const feedLink = attr(feedLinkAttr, "href") || sourceUrl;

  const items: NormalizedExternal["items"] = [];
  const entryRegex = /<entry\b[^>]*>([\s\S]*?)<\/entry>/gi;
  let m: RegExpExecArray | null;
  while ((m = entryRegex.exec(xml)) !== null) {
    const body = m[1];
    const title = firstTag(body, "title");
    // In Atom, <link href="…" /> is common; sometimes multiple <link> — take the alternate or first
    const linkMatches = [...body.matchAll(/<link\b([^>]*)\/?>/gi)];
    let link = "";
    for (const lm of linkMatches) {
      const attrs = lm[1];
      const rel = attr(attrs, "rel") || "alternate";
      const href = attr(attrs, "href");
      if (href && rel === "alternate") { link = href; break; }
      if (href && !link) link = href;
    }
    if (!link) link = firstTag(body, "link");   // some feeds do text link
    const summary = firstTag(body, "summary") || firstTag(body, "content");
    const pub = firstTag(body, "published") || firstTag(body, "updated");
    const thumb = extractThumbnail(body);
    if (!title || !link) continue;
    items.push({
      title:       decodeEntities(title.trim()),
      url:         decodeEntities(link.trim()),
      publishedAt: normalizeDate(pub),
      ...(summary ? { description: htmlToText(summary).slice(0, 240) } : {}),
      ...(thumb   ? { thumbnail: thumb } : {}),
    });
    if (items.length >= 20) break;
  }
  return {
    type: "rss",   // atom is still rendered as feed-shape for the UI
    sourceName: decodeEntities(feedTitle.trim()),
    sourceUrl:  decodeEntities(feedLink.trim()) || sourceUrl,
    items,
  };
}

function firstTag(xml: string, tag: string): string {
  const re = new RegExp(`<${tag}\\b[^>]*>([\\s\\S]*?)<\\/${tag}>`, "i");
  const m = xml.match(re);
  if (!m) return "";
  return m[1].replace(/^<!\[CDATA\[|\]\]>$/g, "").trim();
}

function attr(attrs: string, name: string): string {
  const m = attrs.match(new RegExp(`\\b${name}=["']([^"']*)["']`, "i"));
  return m ? m[1] : "";
}

function extractThumbnail(itemBody: string): string {
  // media:thumbnail / media:content
  const mediaThumb = itemBody.match(/<media:thumbnail\b([^>]*)\/?>/i);
  if (mediaThumb) {
    const url = attr(mediaThumb[1], "url");
    if (url) return url;
  }
  const mediaContent = itemBody.match(/<media:content\b([^>]*)\/?>/i);
  if (mediaContent) {
    const url = attr(mediaContent[1], "url");
    if (url) return url;
  }
  // enclosure with image type
  const enclosure = itemBody.match(/<enclosure\b([^>]*)\/?>/i);
  if (enclosure) {
    const url = attr(enclosure[1], "url");
    const type = attr(enclosure[1], "type");
    if (url && (!type || type.startsWith("image/"))) return url;
  }
  // First <img src=""> in description/content
  const imgMatch = itemBody.match(/<img\b[^>]*src=["']([^"']+)["']/i);
  if (imgMatch) return imgMatch[1];
  return "";
}

function htmlToText(html: string): string {
  return decodeEntities(html.replace(/<[^>]+>/g, " ").replace(/\s+/g, " ").trim());
}

function decodeEntities(s: string): string {
  return s
    .replace(/&amp;/g,  "&")
    .replace(/&lt;/g,   "<")
    .replace(/&gt;/g,   ">")
    .replace(/&quot;/g, "\"")
    .replace(/&apos;/g, "'")
    .replace(/&#39;/g,  "'")
    .replace(/&#8217;/g, "'")
    .replace(/&#8216;/g, "'")
    .replace(/&#8220;/g, "\"")
    .replace(/&#8221;/g, "\"")
    .replace(/&nbsp;/g, " ")
    .replace(/&#(\d+);/g, (_, n) => String.fromCodePoint(Number(n)));
}

function normalizeDate(raw: string): string {
  if (!raw) return "";
  const trimmed = raw.trim();
  const d = new Date(trimmed);
  if (isNaN(d.getTime())) return trimmed;   // preserve if unparseable
  return d.toISOString();
}

// ─── Google JWT verification ────────────────────────────────────────────────
// RS256 signature check via WebCrypto + exp/aud/iss claims. Same pattern
// as the Foundry community worker — JWKS cached in-worker for the duration
// of an invocation. Cold-start optimization; Workers don't share memory.

interface GoogleIdentity {
  sub: string;
  email: string;
  name: string;
  picture?: string;
}

// ─── The dream machine ──────────────────────────────────────────────────────
//
// Free text-to-image for anyone who lands on /dream — the imprint's answer
// to metered, guardrail-heavy generators. POST generates one image through
// the BabyAI Space (which runs our own FLUX.1-schnell weights — sovereign
// first, metered providers as fallback) and returns it. That is ALL this
// worker does: no storage, no shared gallery, no moderation surface.
// Keeping a gallery is the user's move — the page commits to THEIR git
// repo with THEIR token, straight from the browser (Pattern B, BKA-style).
// Anonymous by design; abuse is bounded by two deterministic daily
// counters (per-IP + global), not content policing.

async function dreamImage(request: Request, env: Env): Promise<Response> {
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const { prompt, size, seed, model, lora, loraStrength } = payload as {
    prompt?: string; size?: string; seed?: number; model?: string; lora?: string; loraStrength?: number;
  };
  if (typeof prompt !== "string" || prompt.trim().length === 0) return jsonError(400, "missing prompt");
  if (prompt.length > 2000) return jsonError(413, "prompt too long (max 2000)");
  const pickedSize = typeof size === "string" && DREAM_SIZES.has(size) ? size : "1024x1024";
  const pickedSeed = typeof seed === "number" && Number.isFinite(seed) && seed >= 0 ? Math.floor(seed) : undefined;

  if (model !== undefined && !(typeof model === "string" && Object.hasOwn(IMAGE_MODELS, model))) {
    return jsonError(400, "unknown model");
  }
  const picked = (model ?? "flux") as ImageModel;

  // Deterministic daily caps — the only gate on the free wall. The house holds
  // a key that lifts them: the caps exist to bound what strangers can spend,
  // and the person paying the bill is not a stranger.
  const day = new Date().toISOString().slice(0, 10);
  const admin = isDreamAdmin(request, env);
  const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
  if (picked === "sd15" && !admin) return jsonError(403, "the LoRA bench needs the house key");
  const link = typeof lora === "string" ? lora.trim().split("?")[0]! : "";
  if (link && picked !== "sd15") return jsonError(400, "LoRAs only work with the Stable Diffusion model so far");
  if (link && !LORA_LINK.test(link)) return jsonError(400, "that isn't a link to a .safetensors file on Hugging Face");
  const strength = typeof loraStrength === "number" && Number.isFinite(loraStrength)
    ? Math.min(LORA_MAX_STRENGTH, Math.max(0, loraStrength)) : 0.7;

  // One counter per model, added up for the caps. A side-by-side sends two
  // requests at once, and KV has no atomic add: on one shared key both would
  // read the same number and one picture would go uncounted.
  const models = Object.keys(IMAGE_MODELS) as ImageModel[];
  const tail = (m: ImageModel) => (m === "flux" ? day : `${day}:${m}`);
  const counts = async (prefix: string) => {
    const each = await Promise.all(models.map((m) => env.AA_DREAMS.get(`${prefix}:${tail(m)}`).then((v) => Number(v ?? 0))));
    return { mine: each[models.indexOf(picked)]!, all: each.reduce((x, y) => x + y, 0) };
  };
  const [ipCount, globalCount, adminCount] = await Promise.all([
    counts(`ip:${ip}`),
    counts("global"),
    admin ? counts("admin") : Promise.resolve({ mine: 0, all: 0 }),
  ]);
  if (!admin) {
    if (globalCount.all >= DREAM_GLOBAL_DAILY) {
      return jsonError(429, "the wall has dreamed its fill for today — come back tomorrow");
    }
    if (ipCount.all >= DREAM_IP_DAILY) {
      return jsonError(429, `you've dreamed ${DREAM_IP_DAILY} today — come back tomorrow`);
    }
    if (picked === "qwen" && globalCount.mine >= QWEN_GLOBAL_DAILY) {
      return jsonError(429, "Qwen has painted its fill for today — Flux is still awake");
    }
  }

  // ── Generate ───────────────────────────────────────────────────────
  // Straight to our own GPU first. BabyAI is the fallback, not the route: it
  // is a Space calling a Space, which HF rate-limits into a persistent 429.
  const [w, h] = pickedSize.split("x").map(Number) as [number, number];
  let b64: string | undefined;
  let backend: string | undefined;
  let route: "direct" | "babyai";

  const direct = await generateOnSovereignGpu(env, picked, {
    prompt: prompt.trim(),
    width: w,
    height: h,
    ...(pickedSeed !== undefined ? { seed: pickedSeed } : {}),
    extra: picked === "sd15" ? [link, strength] : [],
  });

  if (direct.ok) {
    b64 = toBase64(direct.png);
    backend = "sovereign";
    route = "direct";
  } else if (picked !== "flux") {
    // A timeout (504) is a slow Space, not a sleeping one, and a restart would
    // throw away the boot it may be in the middle of.
    if (!direct.waking) {
      // What the Space said in its own words ("that file looks made for SDXL"),
      // when it said something; otherwise the raw detail.
      const said = /"error":\s*"([^"]+)"/.exec(direct.detail)?.[1];
      return jsonError(direct.status === 429 ? 429 : 502, said ?? `upstream ${direct.status}: ${direct.detail}`);
    }
    if (direct.status !== 504) await kickSpaceAwake(env, IMAGE_MODELS[picked].spaceId);
    return jsonError(503, "that model is still waking up — give it a few minutes and dream again", { waking: true });
  } else {
    // If the Space is asleep rather than busy, tell it to get up — the page's
    // retries need something to come back to.
    if (direct.waking) await kickSpaceAwake(env, IMAGE_MODELS.flux.spaceId);

    const attempt = await generateThroughBabyAI(env, JSON.stringify({
      prompt: prompt.trim(),
      size: pickedSize,
      ...(pickedSeed !== undefined ? { seed: pickedSeed } : {}),
    }));
    if (!attempt.ok) {
      // Two different failures, told two different ways. A Space still booting
      // is a nap — the browser is asked to try again shortly, in the voice the
      // rest of the page uses. Anything else is a real fault and says so.
      if (attempt.waking) {
        await kickSpaceAwake(env, BABYAI_SPACE_ID);
        return jsonError(503, "our babies are still waking up from their nap — give them a minute and dream again", { waking: true });
      }
      return jsonError(attempt.status, `upstream ${attempt.status}: ${attempt.detail}`);
    }
    const gen = await attempt.resp.json() as { data?: Array<{ b64_json?: string }> };
    b64 = gen.data?.[0]?.b64_json;
    backend = attempt.resp.headers.get("x-babyai-image-backend") ?? undefined;
    route = "babyai";
  }
  if (!b64) return jsonError(502, "generator returned no image");

  // Count it. 25h TTL so day keys clean themselves up. Admin dreams are counted
  // on their own key and left out of both public counters: charging them to the
  // global budget would let a busy afternoon at the keyboard close the free
  // wall to everyone else, which is exactly backwards.
  await Promise.all([
    recordBackend(env, day, backend ?? "unknown"),
    ...(admin
      ? [env.AA_DREAMS.put(`admin:${tail(picked)}`, String(adminCount.mine + 1), { expirationTtl: 90000 })]
      : [
        env.AA_DREAMS.put(`ip:${ip}:${tail(picked)}`, String(ipCount.mine + 1), { expirationTtl: 90000 }),
        env.AA_DREAMS.put(`global:${tail(picked)}`, String(globalCount.mine + 1), { expirationTtl: 90000 }),
      ]),
  ]);

  const dream = {
    id: `${Date.now()}-${crypto.randomUUID().slice(0, 8)}`,
    prompt: prompt.trim(),
    size: pickedSize,
    model: picked,
    ...(link ? { lora: link, loraStrength: strength } : {}),
    ...(pickedSeed !== undefined ? { seed: pickedSeed } : {}),
    createdAt: new Date().toISOString(),
    ...(backend ? { backend } : {}),
    route,
  };

  // The image goes back to the browser and nowhere else. If the user has
  // connected their own repo, the page commits it there with their token.
  return jsonOk({
    dream,
    b64_json: b64,
    // `remaining` keeps its shape for everyone. Admins get nulls — "no number
    // applies" — plus the flag the page reads, rather than a fake big number.
    ...(admin ? { admin: true, adminToday: adminCount.all + 1 } : {}),
    remaining: admin
      ? { you: null, today: null }
      : { you: DREAM_IP_DAILY - ipCount.all - 1, today: DREAM_GLOBAL_DAILY - globalCount.all - 1 },
  });
}

// Is this request the house? A shared secret in X-Dream-Key, compared against
// the worker secret. Deliberately a header and not a query param, so the key
// stays out of URLs, Referers, and any log that records paths.
//
// Two properties matter more than they look. If DREAM_ADMIN_KEY is unset the
// answer is always false — an unconfigured worker grants nothing rather than
// everything. And the comparison runs over every byte regardless of where the
// first mismatch is, so the time it takes says nothing about how much of the
// key a guesser got right.
function isDreamAdmin(request: Request, env: Env): boolean {
  const expected = env.DREAM_ADMIN_KEY;
  if (!expected) return false;
  const given = request.headers.get("X-Dream-Key") ?? "";
  if (given.length !== expected.length) return false;
  let diff = 0;
  for (let i = 0; i < expected.length; i++) diff |= given.charCodeAt(i) ^ expected.charCodeAt(i);
  return diff === 0;
}

// ─── Speak: text in, a WAV out ──────────────────────────────────────
//
// Third of the three, same posture as the other two: anonymous, capped not
// moderated, stores nothing. Chatterbox is MIT top to bottom, which makes this
// the only one of the three with no licensing asterisk anywhere in it.
async function speakText(request: Request, env: Env): Promise<Response> {
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const { text, language, exaggeration, seed, voice, consent } = payload as
    { text?: string; language?: string; exaggeration?: number; seed?: number;
      voice?: string; consent?: boolean };

  if (typeof text !== "string" || !text.trim()) return jsonError(400, "missing text — give it something to say");
  const words = text.trim();
  if (words.length > SPEAK_MAX_CHARS) {
    return jsonError(413, `text too long — ${words.length} characters, and the voice tops out at ${SPEAK_MAX_CHARS}`);
  }
  const lang = typeof language === "string" && SPEAK_LANGS.has(language) ? language : "en";
  // 0.25–2.0 is the model's usable range; the extremes are unstable, so clamp
  // rather than pass a number through that produces noise.
  const exag = typeof exaggeration === "number" && Number.isFinite(exaggeration)
    ? Math.min(2, Math.max(0.25, exaggeration)) : 0.5;
  const pickedSeed = typeof seed === "number" && Number.isFinite(seed) && seed >= 0 ? Math.floor(seed) : 0;

  // A reference voice, if one was sent. Empty means the voice baked into the
  // model's own conditionals.
  let reference = "";
  if (voice !== undefined && voice !== null && voice !== "") {
    if (typeof voice !== "string") return jsonError(400, "voice must be a string");
    if (voice.length > SPEAK_MAX_VOICE) {
      return jsonError(413, "voice clip too large — ten seconds of mono audio is all the model can use");
    }
    const isData = SPEAK_VOICE_DATA.test(voice);
    let isUrl = false;
    if (!isData && /^https:\/\//.test(voice)) {
      try { isUrl = new URL(voice).hostname === SPEAK_VOICE_HOST; } catch { isUrl = false; }
    }
    if (!isData && !isUrl) {
      return jsonError(400, `voice must be an audio data URL or an https link on ${SPEAK_VOICE_HOST}`);
    }
    // Cloning someone's voice without their say-so is the one thing this
    // endpoint can be turned to that the others cannot. We cannot verify the
    // claim, but we can refuse to act without it being made.
    if (consent !== true) {
      return jsonError(400, "cloning a voice needs consent: true — the voice must be yours, or yours to use");
    }
    reference = voice;
  }

  const day = new Date().toISOString().slice(0, 10);
  const admin = isDreamAdmin(request, env);
  const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
  const ipKey = `sip:${ip}:${day}`;
  const globalKey = `sglobal:${day}`;
  const [ipCount, globalCount, adminCount] = await Promise.all([
    env.AA_DREAMS.get(ipKey).then((v) => Number(v ?? 0)),
    env.AA_DREAMS.get(globalKey).then((v) => Number(v ?? 0)),
    admin ? env.AA_DREAMS.get(`sadmin:${day}`).then((v) => Number(v ?? 0)) : Promise.resolve(0),
  ]);
  if (!admin) {
    if (globalCount >= SPEAK_GLOBAL_DAILY) return jsonError(429, "the voice has said its piece for today — come back tomorrow");
    if (ipCount >= SPEAK_IP_DAILY) return jsonError(429, `you've had ${SPEAK_IP_DAILY} readings today — come back tomorrow`);
  }

  const said = await generateSpeechOnChatterbox(env, { text: words, lang, exag, seed: pickedSeed, reference });
  if (!said.ok) {
    if (said.waking) {
      await kickSpaceAwake(env, CHATTERBOX_SPACE_ID);
      return jsonError(503, "our babies are still waking up from their nap — give them a minute and try again", { waking: true });
    }
    // A refusal from the Space is almost always the clip: gr.Error's message
    // doesn't survive Gradio's SSE stream (it arrives as a bare null), so the
    // only honest thing to blame is the one input we just added.
    if (reference) {
      return jsonError(said.status, "that clip couldn't be used as a voice — try a clearer few seconds of speech");
    }
    return jsonError(said.status, `upstream ${said.status}: ${said.detail}`);
  }

  await Promise.all(admin
    ? [env.AA_DREAMS.put(`sadmin:${day}`, String(adminCount + 1), { expirationTtl: 90000 })]
    : [
      env.AA_DREAMS.put(ipKey, String(ipCount + 1), { expirationTtl: 90000 }),
      env.AA_DREAMS.put(globalKey, String(globalCount + 1), { expirationTtl: 90000 }),
    ]);

  return jsonOk({
    speech: {
      id: `${Date.now()}-${crypto.randomUUID().slice(0, 8)}`,
      text: words,
      language: lang,
      exaggeration: exag,
      ...(pickedSeed ? { seed: pickedSeed } : {}),
      // The flag, never the clip: the card can say "in a cloned voice" without
      // a recording of someone's voice ending up in a public repo.
      ...(reference ? { voice: "cloned" } : {}),
      createdAt: new Date().toISOString(),
      backend: "sovereign",
    },
    b64_wav: said.wav,
    ...(admin ? { admin: true, adminToday: adminCount + 1 } : {}),
    remaining: admin
      ? { you: null, today: null }
      : { you: SPEAK_IP_DAILY - ipCount - 1, today: SPEAK_GLOBAL_DAILY - globalCount - 1 },
  });
}

// Chatterbox hands back a file, like FLUX does, so readGradioResult fits as-is.
// An empty `reference` selects the voice baked into the model's own conditionals
// instead of reaching for a sample on someone else's storage, which is what the
// stock Space does on every call. A non-empty one is a clip to clone, which our
// endpoint downloads to disk itself — the stock UI leans on Gradio's filepath
// component for that, and an API caller has no such step.
async function generateSpeechOnChatterbox(
  env: Env,
  opts: { text: string; lang: string; exag: number; seed: number; reference?: string },
): Promise<
  | { ok: true; wav: string }
  | { ok: false; waking: boolean; status: number; detail: string }
> {
  const deadline = Date.now() + SPEAK_ATTEMPT_MS;
  const left = () => Math.max(1_000, deadline - Date.now());
  const auth = { "Authorization": `Bearer ${env.HF_TOKEN}` };
  try {
    // speak(text, language_id, exaggeration, temperature, seed, cfg_weight, reference)
    const queued = await fetch(CHATTERBOX_SPEAK_URL, {
      method: "POST",
      headers: { ...auth, "Content-Type": "application/json" },
      body: JSON.stringify({ data: [
        opts.text, opts.lang, opts.exag, 0.8, opts.seed, 0.5, opts.reference ?? "",
      ] }),
      signal: AbortSignal.timeout(left()),
    });
    if (!queued.ok) {
      const detail = (await queued.text().catch(() => "")).slice(0, 200);
      return { ok: false, waking: queued.status >= 500, status: queued.status, detail };
    }
    const eventId = ((await queued.json()) as { event_id?: string }).event_id;
    if (!eventId) return { ok: false, waking: false, status: 502, detail: "no event_id from the space" };

    const stream = await fetch(`${CHATTERBOX_SPEAK_URL}/${eventId}`, { headers: auth, signal: AbortSignal.timeout(left()) });
    if (!stream.ok || !stream.body) {
      return { ok: false, waking: stream.status >= 500, status: stream.status, detail: "stream not open" };
    }
    const found = await readGradioResult(stream.body, CHATTERBOX_SPACE_ID);
    if (!found.ok) return { ok: false, waking: false, status: 502, detail: found.detail };

    const file = await fetch(found.url, { headers: auth, signal: AbortSignal.timeout(left()) });
    if (!file.ok) return { ok: false, waking: false, status: file.status, detail: "audio download failed" };
    return { ok: true, wav: toBase64(await file.arrayBuffer()) };
  } catch (e) {
    return { ok: false, waking: true, status: 504, detail: (e as Error).message };
  }
}

// ─── Animate: image in, five seconds of video out ───────────────────
//
// Same posture as dreamImage: anonymous, capped not moderated, stores nothing.
// The browser sends the starting frame as a data URL — a dream off the wall or
// an upload, downsized client-side — and gets an MP4 back. Keeping the video
// is the page's job, committed to the visitor's own repo with their own token.
async function animateImage(request: Request, env: Env): Promise<Response> {
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const { image, prompt, seed, seconds, endImage, continues } = payload as
    { image?: string; prompt?: string; seed?: number; seconds?: number;
      endImage?: string; continues?: boolean };

  const isImage = (v: unknown): v is string =>
    typeof v === "string" && /^data:image\/(png|jpeg|webp);base64,/.test(v);
  if (!isImage(image)) return jsonError(400, "image must be a PNG, JPEG or WebP data URL");
  if (image.length > ANIMATE_MAX_IMAGE) return jsonError(413, "image too large — the page should downsize it first");
  if (endImage !== undefined && !isImage(endImage)) {
    return jsonError(400, "endImage must be a PNG, JPEG or WebP data URL");
  }
  if (endImage && endImage.length > ANIMATE_MAX_IMAGE) {
    return jsonError(413, "end image too large — the page should downsize it first");
  }
  const pickedSeconds = typeof seconds === "number" && Number.isFinite(seconds)
    ? Math.min(WAN_MAX_SECONDS, Math.max(WAN_MIN_SECONDS, seconds)) : WAN_MAX_SECONDS;
  const motion = typeof prompt === "string" && prompt.trim() ? prompt.trim() : "";
  if (!motion) return jsonError(400, "missing prompt — describe the motion you want");
  if (motion.length > 2000) return jsonError(413, "prompt too long (max 2000)");
  const pickedSeed = typeof seed === "number" && Number.isFinite(seed) && seed >= 0 ? Math.floor(seed) : undefined;

  // Separate, tighter counters than the stills: a clip costs roughly what a
  // dozen images do. The house key lifts them the same way it lifts dreams.
  const day = new Date().toISOString().slice(0, 10);
  const admin = isDreamAdmin(request, env);
  const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
  const ipKey = `vip:${ip}:${day}`;
  const globalKey = `vglobal:${day}`;
  const [ipCount, globalCount, adminCount] = await Promise.all([
    env.AA_DREAMS.get(ipKey).then((v) => Number(v ?? 0)),
    env.AA_DREAMS.get(globalKey).then((v) => Number(v ?? 0)),
    admin ? env.AA_DREAMS.get(`vadmin:${day}`).then((v) => Number(v ?? 0)) : Promise.resolve(0),
  ]);
  if (!admin) {
    if (globalCount >= ANIMATE_GLOBAL_DAILY) {
      return jsonError(429, "the projector has run its reels for today — come back tomorrow");
    }
    if (ipCount >= ANIMATE_IP_DAILY) {
      return jsonError(429, `you've animated ${ANIMATE_IP_DAILY} today — come back tomorrow`);
    }
  }

  const made = await generateVideoOnWan(env, {
    image,
    prompt: motion,
    seconds: pickedSeconds,
    continues: continues === true,
    ...(endImage ? { endImage } : {}),
    ...(pickedSeed !== undefined ? { seed: pickedSeed } : {}),
  });
  if (!made.ok) {
    if (made.waking) {
      await kickSpaceAwake(env, WAN_SPACE_ID);
      return jsonError(503, "our babies are still waking up from their nap — give them a minute and try again", { waking: true });
    }
    return jsonError(made.status, `upstream ${made.status}: ${made.detail}`);
  }

  await Promise.all(admin
    ? [env.AA_DREAMS.put(`vadmin:${day}`, String(adminCount + 1), { expirationTtl: 90000 })]
    : [
      env.AA_DREAMS.put(ipKey, String(ipCount + 1), { expirationTtl: 90000 }),
      env.AA_DREAMS.put(globalKey, String(globalCount + 1), { expirationTtl: 90000 }),
    ]);

  return jsonOk({
    video: {
      id: `${Date.now()}-${crypto.randomUUID().slice(0, 8)}`,
      prompt: motion,
      seconds: pickedSeconds,
      seed: made.seed,
      createdAt: new Date().toISOString(),
      backend: "sovereign",
    },
    b64_mp4: made.mp4,
    // Where the next clip would pick up, lossless. Not part of `video`, which
    // the page writes into the visitor's manifest as it stands.
    ...(made.lastFrame ? { lastFrame: made.lastFrame } : {}),
    ...(admin ? { admin: true, adminToday: adminCount + 1 } : {}),
    remaining: admin
      ? { you: null, today: null }
      : { you: ANIMATE_IP_DAILY - ipCount - 1, today: ANIMATE_GLOBAL_DAILY - globalCount - 1 },
  });
}

// Several clips in, one MP4 out. Stores nothing, like everything else here. No
// GPU is involved, so this neither touches nor checks the video counters.
async function joinClips(request: Request, env: Env): Promise<Response> {
  // Turn an oversized body away before reading it, where the header allows.
  if (Number(request.headers.get("Content-Length") ?? 0) > JOIN_MAX_CHARS + 10_000) {
    return jsonError(413, "those clips are too large to join");
  }
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const { clips } = payload as { clips?: unknown };
  if (!Array.isArray(clips) || clips.length < 2 || clips.length > JOIN_MAX_CLIPS) {
    return jsonError(400, `send 2 to ${JOIN_MAX_CLIPS} clips`);
  }
  let chars = 0;
  for (const c of clips) {
    if (typeof c !== "string" || !c.startsWith("data:video/mp4;base64,")) {
      return jsonError(400, "each clip must be an MP4 data URL");
    }
    chars += c.length;
  }
  if (chars > JOIN_MAX_CHARS) return jsonError(413, "those clips are too large to join");

  const admin = isDreamAdmin(request, env);
  const day = new Date().toISOString().slice(0, 10);
  const key = `jip:${request.headers.get("CF-Connecting-IP") ?? "unknown"}:${day}`;
  if (!admin) {
    const count = Number((await env.AA_DREAMS.get(key)) ?? 0);
    if (count >= JOIN_IP_DAILY) return jsonError(429, "that's all the joining for today — come back tomorrow");
    await env.AA_DREAMS.put(key, String(count + 1), { expirationTtl: 90000 });
  }

  const done = await callWan(env, WAN_JOIN_URL, [JSON.stringify(clips)], JOIN_ATTEMPT_MS);
  if (!done.ok) {
    if (done.waking) {
      await kickSpaceAwake(env, WAN_SPACE_ID);
      return jsonError(503, "our babies are still waking up from their nap — give them a minute and try again", { waking: true });
    }
    return jsonError(done.status, `upstream ${done.status}: ${done.detail}`);
  }
  const mp4 = mp4From(done.data[0]);
  if (!mp4) return jsonError(502, "space returned no mp4");
  return jsonOk({ b64_mp4: mp4 });
}

// One call to the Wan Space. The same three-step Gradio protocol as FLUX, but
// the result arrives inline: the complete payload is {video: "data:video/mp4;
// base64,…", seed}, so there is no file to fetch afterwards.
async function generateVideoOnWan(
  env: Env,
  opts: {
    image: string; prompt: string; seconds: number; continues: boolean;
    endImage?: string; seed?: number;
  },
): Promise<
  | { ok: true; mp4: string; seed: number | undefined; lastFrame: string | undefined }
  | { ok: false; waking: boolean; status: number; detail: string }
> {
  // generate_video(image_b64, prompt, steps, negative_prompt, duration_seconds,
  //                guidance_scale, guidance_scale_2, seed, randomize_seed)
  // generate_clip takes the same, then end_image_b64 and continues.
  // Guidance stays at 1.0: the Lightx2v LoRA distils classifier-free guidance
  // away, so a negative prompt would have nothing to push against.
  const special = !!opts.endImage || opts.continues;
  const done = await callWan(env, special ? WAN_CLIP_URL : WAN_GENERATE_URL, [
    opts.image, opts.prompt, WAN_STEPS, "", opts.seconds, 1.0, 1.0,
    opts.seed ?? 0, opts.seed === undefined,
    ...(special ? [opts.endImage ?? "", opts.continues] : []),
  ], WAN_ATTEMPT_MS);
  if (!done.ok) return done;
  const mp4 = mp4From(done.data[0]);
  if (!mp4) return { ok: false, waking: false, status: 502, detail: "space returned no mp4" };
  const out = done.data[0] as { seed?: number; last_frame?: string };
  return { ok: true, mp4, seed: out.seed, lastFrame: out.last_frame };
}

// The base64 of the MP4 in a Wan Space answer, or null if there isn't one.
function mp4From(out: unknown): string | null {
  const video = (out as { video?: unknown } | undefined)?.video;
  const prefix = "data:video/mp4;base64,";
  return typeof video === "string" && video.startsWith(prefix) ? video.slice(prefix.length) : null;
}

async function callWan(env: Env, url: string, data: unknown[], budgetMs: number): Promise<
  | { ok: true; data: unknown[] }
  | { ok: false; waking: boolean; status: number; detail: string }
> {
  const deadline = Date.now() + budgetMs;
  const left = () => Math.max(1_000, deadline - Date.now());
  const auth = { "Authorization": `Bearer ${env.HF_TOKEN}` };
  try {
    const queued = await fetch(url, {
      method: "POST",
      headers: { ...auth, "Content-Type": "application/json" },
      body: JSON.stringify({ data }),
      signal: AbortSignal.timeout(left()),
    });
    if (!queued.ok) {
      const detail = (await queued.text().catch(() => "")).slice(0, 200);
      return { ok: false, waking: queued.status >= 500, status: queued.status, detail };
    }
    const eventId = ((await queued.json()) as { event_id?: string }).event_id;
    if (!eventId) return { ok: false, waking: false, status: 502, detail: "no event_id from the space" };

    const stream = await fetch(`${url}/${eventId}`, { headers: auth, signal: AbortSignal.timeout(left()) });
    if (!stream.ok || !stream.body) {
      return { ok: false, waking: stream.status >= 500, status: stream.status, detail: "stream not open" };
    }
    const done = await readGradioComplete(stream.body);
    return done.ok ? done : { ok: false, waking: false, status: 502, detail: done.detail };
  } catch (e) {
    return { ok: false, waking: true, status: 504, detail: (e as Error).message };
  }
}

// Which backend served each dream, tallied by day.
//
// The sovereign ZeroGPU path is free and the provider fallback is metered, so a
// silent slide from one to the other spends money while every response stays
// 200. That is not hypothetical: on 2026-09-10 a token that failed to attribute
// ZeroGPU quota sent every image to the paid path for a day, and the only tell
// was a field in the response nobody was reading. Now it leaves a trail.
//
// Read-modify-write on KV drops the occasional increment when two dreams land
// together. That is acceptable here — this is a trend signal, not an invoice.
async function recordBackend(env: Env, day: string, backend: string): Promise<void> {
  const key = `backend:${day}:${backend}`;
  const n = Number((await env.AA_DREAMS.get(key)) ?? 0);
  await env.AA_DREAMS.put(key, String(n + 1), { expirationTtl: DREAM_BACKEND_TTL_S });
}

// GET /api/dream/backends — the trail, newest day first.
//
// `sovereignPct` is the number to glance at: 100 means the free GPU served
// everything, and anything well below it means the metered fallback is carrying
// traffic and something upstream wants looking at.
async function dreamBackends(env: Env): Promise<Response> {
  const { keys } = await env.AA_DREAMS.list({ prefix: "backend:" });
  // Read every key first, then aggregate synchronously — folding into a map
  // inside the async callbacks would let two same-day keys clobber each other.
  const rows = await Promise.all(keys.map(async (k) => {
    const [, day, name] = k.name.split(":");
    return { day, name, n: Number((await env.AA_DREAMS.get(k.name)) ?? 0) };
  }));

  const byDay = new Map<string, Record<string, number>>();
  for (const { day, name, n } of rows) {
    if (!day || !name) continue;
    const row = byDay.get(day) ?? {};
    row[name] = (row[name] ?? 0) + n;
    byDay.set(day, row);
  }

  const days = [...byDay.entries()]
    .sort((a, b) => b[0].localeCompare(a[0]))
    .map(([date, counts]) => {
      const total = Object.values(counts).reduce((a, b) => a + b, 0);
      return {
        date,
        ...counts,
        total,
        sovereignPct: total ? Math.round(((counts.sovereign ?? 0) / total) * 100) : null,
      };
    });

  return jsonOk({ days, note: "sovereignPct below 100 means the metered fallback served traffic" });
}

// Tell a sleeping Space to get up, through the control plane.
//
// Deliberately NOT another request to the app: that is the thing we just
// observed failing. `POST /api/spaces/{id}/restart` is an explicit instruction
// that returns at once and boots server-side regardless of who is listening.
//
// Throttled through KV because this is reachable from a public page: the first
// visitor in a five-minute window pays the call, everyone else just gets the
// nap message while the boot they triggered finishes. Failures are swallowed —
// the visitor's answer does not depend on this working, and cron-hub is still
// watching the Space on its own schedule.
async function kickSpaceAwake(env: Env, spaceId: string): Promise<void> {
  const key = `wake:${spaceId}`;
  if (await env.AA_DREAMS.get(key)) return;
  await env.AA_DREAMS.put(key, new Date().toISOString(), { expirationTtl: DREAM_WAKE_THROTTLE_S });
  await fetch(`https://huggingface.co/api/spaces/${spaceId}/restart`, {
    method: "POST",
    headers: { "Authorization": `Bearer ${env.HF_TOKEN}` },
    signal: AbortSignal.timeout(10_000),
  }).catch(() => {});
}

// Generate on the sovereign GPU, talking to the Gradio Space directly.
//
// Three steps, which is the whole Gradio REST protocol: POST the inputs and get
// an event id; read the SSE stream until `complete` carries the output file;
// download that file. The Space emits PNG (we set `format="png"` on its Image
// component for exactly this reason), so the bytes pass straight through — a
// Worker has no image library to convert with.
async function generateOnSovereignGpu(
  env: Env,
  model: ImageModel,
  opts: { prompt: string; width: number; height: number; seed?: number; extra?: unknown[] },
): Promise<
  | { ok: true; png: ArrayBuffer }
  | { ok: false; waking: boolean; status: number; detail: string }
> {
  const headers = { "Authorization": `Bearer ${env.HF_TOKEN}`, "Content-Type": "application/json" };
  const { spaceId, steps, attemptMs } = IMAGE_MODELS[model];
  const url = inferUrl(spaceId);
  const deadline = Date.now() + attemptMs;
  const left = () => Math.max(1_000, deadline - Date.now());

  try {
    // infer(prompt, seed, randomize_seed, width, height, num_inference_steps, ...extra)
    const queued = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify({
        data: [opts.prompt, opts.seed ?? 0, opts.seed === undefined, opts.width, opts.height, steps, ...(opts.extra ?? [])],
      }),
      signal: AbortSignal.timeout(left()),
    });
    if (!queued.ok) {
      const detail = (await queued.text().catch(() => "")).slice(0, 200);
      // 429 is the rate limit that caused this whole redesign; 5xx is a nap.
      return { ok: false, waking: queued.status >= 500, status: queued.status, detail };
    }
    const eventId = ((await queued.json()) as { event_id?: string }).event_id;
    if (!eventId) return { ok: false, waking: false, status: 502, detail: "no event_id from the space" };

    // A 200 here means *queued*, never *succeeded* — the result arrives on the
    // stream, and a bad payload fails inside the app well after this point.
    const stream = await fetch(`${url}/${eventId}`, {
      headers: { "Authorization": `Bearer ${env.HF_TOKEN}` },
      signal: AbortSignal.timeout(left()),
    });
    if (!stream.ok || !stream.body) {
      return { ok: false, waking: stream.status >= 500, status: stream.status, detail: "stream not open" };
    }

    const fileUrl = await readGradioResult(stream.body, spaceId);
    if (!fileUrl.ok) return { ok: false, waking: false, status: 502, detail: fileUrl.detail };

    const file = await fetch(fileUrl.url, {
      headers: { "Authorization": `Bearer ${env.HF_TOKEN}` },
      signal: AbortSignal.timeout(left()),
    });
    if (!file.ok) return { ok: false, waking: false, status: file.status, detail: "result download failed" };
    return { ok: true, png: await file.arrayBuffer() };
  } catch (e) {
    // Timed out, or the connection dropped. Treat as transient.
    return { ok: false, waking: true, status: 504, detail: (e as Error).message };
  }
}

// Read a Gradio SSE stream to its `complete` event and return the payload.
// `generating` and `heartbeat` events are chatter; `error` is the app itself
// rejecting the call, which is a 502 for us and not worth retrying.
async function readGradioComplete(
  body: ReadableStream<Uint8Array>,
): Promise<{ ok: true; data: unknown[] } | { ok: false; detail: string }> {
  const reader = body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  let event = "";
  try {
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += value;
      let nl: number;
      while ((nl = buffer.indexOf("\n")) !== -1) {
        const line = buffer.slice(0, nl).trim();
        buffer = buffer.slice(nl + 1);
        if (line.startsWith("event:")) { event = line.slice(6).trim(); continue; }
        if (!line.startsWith("data:")) continue;
        const payload = line.slice(5).trim();
        if (event === "error") return { ok: false, detail: `space error: ${payload.slice(0, 200)}` };
        if (event !== "complete") continue;
        const parsed = JSON.parse(payload) as unknown;
        return Array.isArray(parsed) ? { ok: true, data: parsed } : { ok: false, detail: "complete event was not a list" };
      }
    }
    return { ok: false, detail: "stream ended before complete" };
  } finally {
    await reader.cancel().catch(() => {});
  }
}

// An image model's output is a file: pull its URL out of the complete payload.
async function readGradioResult(
  body: ReadableStream<Uint8Array>,
  spaceId: string,
): Promise<{ ok: true; url: string } | { ok: false; detail: string }> {
  const done = await readGradioComplete(body);
  if (!done.ok) return done;
  const first = done.data[0] as { url?: string; path?: string } | undefined;
  if (!first) return { ok: false, detail: "complete event carried no file" };
  const url = first.url
    ?? (first.path ? `https://${spaceId.split("/")[1]}.hf.space/gradio_api/file=${first.path}` : undefined);
  return url ? { ok: true, url } : { ok: false, detail: "no url or path in result" };
}

// ArrayBuffer → base64, chunked. A megabyte of PNG spread into
// String.fromCharCode in one call overflows the argument limit.
function toBase64(buf: ArrayBuffer): string {
  const bytes = new Uint8Array(buf);
  let binary = "";
  const CHUNK = 0x8000;
  for (let i = 0; i < bytes.length; i += CHUNK) {
    binary += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
  }
  return btoa(binary);
}

// One generation call. Deliberately no retry loop.
//
// The first version budgeted 70s and retried with backoff, which was the wrong
// trade: when the Space is asleep HF answers 503 in about a second, so the
// retries bought nothing and the browser sat on a dead button for over a
// minute with no way to tell a slow dream from a broken one. Waiting is the
// *browser's* job — it can show a countdown and let the visitor walk away.
// Here we answer fast and say which kind of failure it was.
//
// A 5xx means the Space is booting: report it as waking so the page retries.
// A 4xx is a verdict — bad token, rejected prompt — and is passed through.
async function generateThroughBabyAI(env: Env, body: string): Promise<
  | { ok: true; resp: Response }
  | { ok: false; waking: boolean; status: number; detail: string }
> {
  try {
    const resp = await fetch(BABYAI_IMAGES_URL, {
      method: "POST",
      headers: { "Authorization": `Bearer ${env.HF_TOKEN}`, "Content-Type": "application/json" },
      body,
      signal: AbortSignal.timeout(DREAM_ATTEMPT_MS),
    });
    if (resp.ok) return { ok: true, resp };
    const detail = (await resp.text().catch(() => "")).slice(0, 300);
    return { ok: false, waking: resp.status >= 500, status: resp.status, detail };
  } catch (e) {
    // Timed out or the connection dropped mid-boot — same answer to the page.
    return { ok: false, waking: true, status: 504, detail: (e as Error).message };
  }
}

const GOOGLE_CERTS_URL = "https://www.googleapis.com/oauth2/v3/certs";

interface JWK {
  kid: string; kty: string; alg: string; n: string; e: string; use: string;
}

let jwksCache: { keys: JWK[]; fetchedAt: number } | null = null;

async function getGoogleJwks(): Promise<JWK[]> {
  if (jwksCache && Date.now() - jwksCache.fetchedAt < 3_600_000) {
    return jwksCache.keys;
  }
  const resp = await fetch(GOOGLE_CERTS_URL);
  if (!resp.ok) throw new Error(`failed to fetch Google JWKS: ${resp.status}`);
  const data = await resp.json() as { keys: JWK[] };
  jwksCache = { keys: data.keys, fetchedAt: Date.now() };
  return data.keys;
}

function base64UrlDecode(s: string): Uint8Array {
  const padded = s.replace(/-/g, "+").replace(/_/g, "/") + "===".slice((s.length + 3) % 4);
  const bin = atob(padded);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  return bytes;
}

function decodeJwtPart(s: string): unknown {
  const bytes = base64UrlDecode(s);
  return JSON.parse(new TextDecoder().decode(bytes));
}

async function verifyGoogleToken(jwt: string, env: Env): Promise<GoogleIdentity | null> {
  const parts = jwt.split(".");
  if (parts.length !== 3) return null;
  const [headerB64, payloadB64, signatureB64] = parts;

  let header: { alg?: string; kid?: string };
  let payload: { iss?: string; aud?: string; exp?: number; email?: string; name?: string; sub?: string; picture?: string };
  try {
    header  = decodeJwtPart(headerB64)  as typeof header;
    payload = decodeJwtPart(payloadB64) as typeof payload;
  } catch {
    return null;
  }

  if (payload.iss !== "https://accounts.google.com" && payload.iss !== "accounts.google.com") return null;
  const allowed = env.GOOGLE_CLIENT_IDS.split(",").map((s) => s.trim()).filter(Boolean);
  if (!payload.aud || !allowed.includes(payload.aud)) return null;
  if (typeof payload.exp !== "number" || payload.exp * 1000 < Date.now()) return null;
  if (header.alg !== "RS256" || !header.kid) return null;

  const keys = await getGoogleJwks();
  const jwk = keys.find((k) => k.kid === header.kid);
  if (!jwk) return null;

  const key = await crypto.subtle.importKey(
    "jwk",
    { kty: jwk.kty, n: jwk.n, e: jwk.e, alg: "RS256", ext: true },
    { name: "RSASSA-PKCS1-v1_5", hash: "SHA-256" },
    false,
    ["verify"],
  );
  const signature = base64UrlDecode(signatureB64);
  const signed = new TextEncoder().encode(`${headerB64}.${payloadB64}`);
  const ok = await crypto.subtle.verify("RSASSA-PKCS1-v1_5", key, signature, signed);
  if (!ok) return null;

  if (!payload.sub || !payload.email || !payload.name) return null;
  return { sub: payload.sub, email: payload.email, name: payload.name, picture: payload.picture };
}

// ─── Owned posts: publish (POSSE origin) + feed (syndication source) ─────────
//
// The strangle: you compose ONCE here. The canonical copy is committed to the
// content repo (git-as-database); the silos (Bluesky today, more later) get
// syndicated copies that link back to the canonical. /api/feed emits that
// owned store as RSS / JSON Feed — a first-class source anything can subscribe
// to, including other creators' HQs. The owned site is the origin; the big
// platforms become pipes.

interface Post {
  id: string;                    // `<ms-timestamp>-<8-char>` — sortable, unique
  text: string;
  title?: string;
  media?: string[];              // URLs, shown on the owned site
  author: { name: string; email: string; sub: string };  // sub = last 8 of Google sub
  createdAt: string;             // ISO
  canonicalUrl: string;          // the owned-site permalink (the origin)
  syndications: Array<{ platform: string; url: string }>;  // where copies landed
}

// Resolve a stream key to its repo — either an imprint allowlist key, or a
// roster creator's slug (their own registered repo). Roster resolution is what
// lets any registered creator publish to their own soil, not just the imprint.
async function resolveStream(key: string): Promise<{ owner: string; repo: string; creator: CreatorRecord | null } | null> {
  const allow = REPO_ALLOWLIST[key];
  if (allow) return { owner: allow.owner, repo: allow.repo, creator: null };
  const roster = await fetchRoster();
  const rec = roster?.find((c) => c.slug === key) ?? null;
  if (rec && typeof rec.repo === "string" && REPO_RE.test(rec.repo)) {
    const [owner, repo] = rec.repo.split("/");
    return { owner, repo, creator: rec };
  }
  return null;
}

async function publishPost(request: Request, env: Env): Promise<Response> {
  const payload = await parseJson(request);
  if (!payload) return jsonError(400, "invalid JSON body");
  const { googleIdToken, content, text, title, media, syndicate } = payload as {
    googleIdToken?: string; content?: string; text?: string; title?: string;
    media?: unknown; syndicate?: unknown;
  };
  if (typeof googleIdToken !== "string") return jsonError(400, "missing googleIdToken");
  if (typeof content !== "string" || content.length === 0) return jsonError(400, "missing content stream");
  if (typeof text !== "string" || text.trim().length === 0) return jsonError(400, "missing text");
  if (text.length > 10000) return jsonError(413, "post too long (max 10000)");

  const identity = await verifyGoogleToken(googleIdToken, env);
  if (!identity) return jsonError(401, "invalid or expired Google token");

  const stream = await resolveStream(content);
  if (!stream) return jsonError(400, `unknown content stream "${content}"`);
  // A roster creator may only post to their own registered stream; the imprint
  // allowlist streams stay open to the imprint's signed-in operators.
  if (stream.creator && stream.creator.registeredBy !== identity.email) {
    return jsonError(403, `"${content}" isn't yours to post to`);
  }
  const { owner, repo } = stream;
  const mediaUrls = Array.isArray(media)
    ? media.filter((m): m is string => typeof m === "string").slice(0, 8) : undefined;
  const targets = Array.isArray(syndicate)
    ? syndicate.filter((s): s is string => typeof s === "string") : [];

  const id = `${Date.now()}-${crypto.randomUUID().slice(0, 8)}`;
  const post: Post = {
    id,
    text: text.trim(),
    ...(typeof title === "string" && title.trim() ? { title: title.trim() } : {}),
    ...(mediaUrls && mediaUrls.length ? { media: mediaUrls } : {}),
    author: { name: identity.name, email: identity.email, sub: identity.sub.slice(-8) },
    createdAt: new Date().toISOString(),
    canonicalUrl: `${SITE_BASE}/${content}/posts/${id}`,
    syndications: [],
  };

  // Syndicate OUT first, so the canonical record captures where copies landed.
  const notes: string[] = [];
  if (targets.includes("bluesky")) {
    if (env.BLUESKY_HANDLE && env.BLUESKY_APP_PASSWORD) {
      try {
        const url = await publishToBluesky(env, post.text, post.canonicalUrl);
        if (url) post.syndications.push({ platform: "bluesky", url });
      } catch (e) {
        notes.push(`bluesky: ${e instanceof Error ? e.message : String(e)}`);
      }
    } else {
      notes.push("bluesky: not configured (set BLUESKY_HANDLE + BLUESKY_APP_PASSWORD secrets)");
    }
  }
  // RSS-out needs no push: the post is now the newest item at /api/feed?content=<content>.

  const committed = await commitPost(env, owner, repo, post, identity.email);
  if ("error" in committed) return jsonError(committed.status, committed.error);

  return jsonOk({ post, syndicated: post.syndications, feedUrl: `/api/feed?content=${content}`, notes });
}

// GET → prepend → PUT posts.json (git-as-database), same shape as registerCreator.
async function commitPost(
  env: Env, owner: string, repo: string, post: Post, actorEmail: string,
): Promise<{ ok: true } | { error: string; status: number }> {
  const contentsUrl = `https://api.github.com/repos/${owner}/${repo}/contents/${POSTS_FILE_PATH}`;
  const getResp = await ghFetch(env, contentsUrl);
  let posts: Post[] = [];
  let sha: string | undefined;
  if (getResp.ok) {
    const file = await getResp.json() as { content: string; sha: string; encoding: string };
    sha = file.sha;
    if (file.encoding === "base64") {
      try { posts = JSON.parse(b64decodeUtf8(file.content)) as Post[]; } catch { posts = []; }
    }
  } else if (getResp.status !== 404) {
    return { error: `couldn't read ${POSTS_FILE_PATH}: HTTP ${getResp.status}`, status: 500 };
  }
  if (!Array.isArray(posts)) posts = [];
  posts.unshift(post);                             // newest first
  if (posts.length > 1000) posts = posts.slice(0, 1000);

  const body: Record<string, unknown> = {
    message: `post ${post.id}${post.title ? ` — ${post.title}` : ""}\n\nvia /api/publish by ${actorEmail}`,
    content: b64encodeUtf8(JSON.stringify(posts, null, 2) + "\n"),
  };
  if (sha) body.sha = sha;
  const putResp = await ghFetch(env, contentsUrl, { method: "PUT", body: JSON.stringify(body) });
  if (!putResp.ok) return { error: `commit failed: HTTP ${putResp.status}`, status: putResp.status };
  return { ok: true };
}

// Post to Bluesky via the AT Protocol. Teaser + canonical link (POSSE), with a
// facet so the link is clickable. Returns the bsky.app permalink.
async function publishToBluesky(env: Env, text: string, link: string): Promise<string | null> {
  const sess = await fetch("https://bsky.social/xrpc/com.atproto.server.createSession", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ identifier: env.BLUESKY_HANDLE, password: env.BLUESKY_APP_PASSWORD }),
  });
  if (!sess.ok) throw new Error(`createSession HTTP ${sess.status}`);
  const { accessJwt, did } = await sess.json() as { accessJwt: string; did: string };

  const teaser = text.length > 260 ? text.slice(0, 259) + "…" : text;
  const prefix = `${teaser}\n\n`;
  const postText = `${prefix}${link}`;
  const enc = new TextEncoder();
  const byteStart = enc.encode(prefix).length;
  const byteEnd = byteStart + enc.encode(link).length;
  const record = {
    $type: "app.bsky.feed.post",
    text: postText,
    createdAt: new Date().toISOString(),
    facets: [{
      index: { byteStart, byteEnd },
      features: [{ $type: "app.bsky.richtext.facet#link", uri: link }],
    }],
  };
  const create = await fetch("https://bsky.social/xrpc/com.atproto.repo.createRecord", {
    method: "POST",
    headers: { "Content-Type": "application/json", "Authorization": `Bearer ${accessJwt}` },
    body: JSON.stringify({ repo: did, collection: "app.bsky.feed.post", record }),
  });
  if (!create.ok) throw new Error(`createRecord HTTP ${create.status}`);
  const { uri } = await create.json() as { uri: string };
  const rkey = uri.split("/").pop();
  return rkey ? `https://bsky.app/profile/${env.BLUESKY_HANDLE}/post/${rkey}` : null;
}

// The POSSE origin feed. Reads the canonical posts store (raw = CDN-cached, no
// token) and emits RSS 2.0 (default) or JSON Feed 1.1.
async function getFeed(_env: Env, url: URL): Promise<Response> {
  const content = url.searchParams.get("content") ?? "";
  const format = (url.searchParams.get("format") ?? "rss").toLowerCase();
  const stream = await resolveStream(content);
  if (!stream) return jsonError(400, `unknown content stream "${content}"`);

  const rawUrl = `https://raw.githubusercontent.com/${stream.owner}/${stream.repo}/HEAD/${POSTS_FILE_PATH}`;
  const resp = await fetch(rawUrl);
  let posts: Post[] = [];
  if (resp.ok) { try { posts = await resp.json() as Post[]; } catch { posts = []; } }
  if (!Array.isArray(posts)) posts = [];

  const title = `${content} · Algorithmic Arts`;
  const home = `${SITE_BASE}/${content}`;
  if (format === "json") {
    return new Response(JSON.stringify(jsonFeed(title, home, url.href, posts), null, 2), {
      headers: { "Content-Type": "application/feed+json; charset=utf-8", "Cache-Control": "public, max-age=300" },
    });
  }
  return new Response(rssFeed(title, home, posts), {
    headers: { "Content-Type": "application/rss+xml; charset=utf-8", "Cache-Control": "public, max-age=300" },
  });
}

function rssFeed(title: string, link: string, posts: Post[]): string {
  const items = posts.map((p) => {
    const t = p.title ?? (p.text.length > 80 ? p.text.slice(0, 77) + "…" : p.text);
    const pub = new Date(p.createdAt).toUTCString();
    return `    <item>
      <title>${xmlEscape(t)}</title>
      <link>${xmlEscape(p.canonicalUrl)}</link>
      <guid isPermaLink="false">${xmlEscape(p.id)}</guid>
      <pubDate>${pub}</pubDate>
      <description>${xmlEscape(p.text)}</description>
    </item>`;
  }).join("\n");
  return `<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0"><channel>
    <title>${xmlEscape(title)}</title>
    <link>${xmlEscape(link)}</link>
    <description>${xmlEscape(title)} — published on its own soil, syndicated everywhere.</description>
${items}
  </channel></rss>`;
}

function jsonFeed(title: string, homeUrl: string, feedUrl: string, posts: Post[]): unknown {
  return {
    version: "https://jsonfeed.org/version/1.1",
    title,
    home_page_url: homeUrl,
    feed_url: feedUrl,
    items: posts.map((p) => ({
      id: p.id,
      url: p.canonicalUrl,
      ...(p.title ? { title: p.title } : {}),
      content_text: p.text,
      date_published: p.createdAt,
      author: { name: p.author.name },
      ...(p.media && p.media.length ? { attachments: p.media.map((u) => ({ url: u, mime_type: "image/*" })) } : {}),
    })),
  };
}

function xmlEscape(s: string): string {
  return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
          .replace(/"/g, "&quot;").replace(/'/g, "&apos;");
}

function b64encodeUtf8(str: string): string {
  const bytes = new TextEncoder().encode(str);
  let bin = "";
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin);
}

function b64decodeUtf8(b64: string): string {
  const bin = atob(b64.replace(/\n/g, ""));
  const bytes = Uint8Array.from(bin, (c) => c.charCodeAt(0));
  return new TextDecoder().decode(bytes);
}

// ─── Helpers ────────────────────────────────────────────────────────────────

async function ghFetch(env: Env, url: string, init: RequestInit = {}): Promise<Response> {
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${env.GITHUB_TOKEN}`);
  headers.set("Accept", "application/vnd.github+json");
  headers.set("X-GitHub-Api-Version", "2022-11-28");
  headers.set("User-Agent", "algorithmic-arts-community-worker");
  if (init.body && !headers.has("Content-Type")) headers.set("Content-Type", "application/json");
  return fetch(url, { ...init, headers });
}

function attributedBody(identity: GoogleIdentity, body: string): string {
  // Attribution in the body header so it survives the bot identity.
  // The last 8 chars of Google's per-account `sub` are kept in a
  // trailer so we can match posts to authors later (edit / delete
  // paths in a future phase).
  const subHash = identity.sub.slice(-8);
  return `**${identity.name}**\n\n${body.trim()}\n\n<sub>posted via algorithmic-arts.binary-blender.com · sub:${subHash}</sub>`;
}

async function parseJson(request: Request): Promise<unknown | null> {
  try { return await request.json(); } catch { return null; }
}

async function passUpstreamError(resp: Response): Promise<Response> {
  const text = await resp.text();
  return jsonError(resp.status, `upstream ${resp.status}: ${text.slice(0, 500)}`);
}

function jsonOk(data: unknown): Response {
  return new Response(JSON.stringify(data), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

function jsonError(status: number, message: string, extra?: Record<string, unknown>): Response {
  return new Response(JSON.stringify({ error: message, ...extra }), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

function preflight(request: Request): Response {
  const origin = request.headers.get("Origin");
  if (origin === null || !ALLOWED_ORIGINS.has(origin)) {
    return new Response("forbidden origin", { status: 403 });
  }
  return new Response(null, {
    status: 204,
    headers: {
      "Access-Control-Allow-Origin":  origin,
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Authorization, Accept, X-Dream-Key",
      "Access-Control-Max-Age":       "86400",
      "Vary":                         "Origin",
    },
  });
}

function withCors(response: Response, origin: string | null): Response {
  if (!origin) return response;
  const headers = new Headers(response.headers);
  headers.set("Access-Control-Allow-Origin", origin);
  headers.set("Vary", "Origin");
  return new Response(response.body, { status: response.status, headers });
}
