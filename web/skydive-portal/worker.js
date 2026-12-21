// Skydive Research Demo Portal — Cloudflare Worker (ES Module)
// Serves index.html, manifest.json, 1080p MP4 demos (HTTP 206 Range streaming),
// preview PNGs, and JSON traces from Aliyun OSS (cn-shenzhen) using Web Crypto
// HMAC-SHA1 presigned URLs, zero-buffer streaming, and Cloudflare Edge caching.

const ALLOWED_MEDIA_RE = /^(?:[a-zA-Z0-9._-]+\.(?:mp4|json|html)|(?:previews|traces)\/[a-zA-Z0-9._-]+\.(?:png|json))$/;

const MIME_TYPES = {
  html: "text/html; charset=utf-8",
  mp4: "video/mp4",
  png: "image/png",
  json: "application/json; charset=utf-8",
};

function getExt(path) {
  const idx = path.lastIndexOf(".");
  return idx >= 0 ? path.slice(idx + 1).toLowerCase() : "";
}

async function hmacSha1Base64(secret, message) {
  const enc = new TextEncoder();
  const key = await crypto.subtle.importKey(
    "raw",
    enc.encode(secret),
    { name: "HMAC", hash: "SHA-1" },
    false,
    ["sign"]
  );
  const sig = await crypto.subtle.sign("HMAC", key, enc.encode(message));
  const bytes = new Uint8Array(sig);
  let bin = "";
  for (let i = 0; i < bytes.length; i++) bin += String.fromCharCode(bytes[i]);
  return btoa(bin);
}

async function buildSignedOssUrl(env, method, objectKey, ttlWindowSec = 900) {
  const bucket = env.OSS_BUCKET || "env-reconstruct-acs-sz";
  const endpoint = (env.OSS_ENDPOINT || "https://env-reconstruct-acs-sz.oss-cn-shenzhen.aliyuncs.com").replace(/\/+$/, "");
  const ak = env.OSS_ACCESS_KEY_ID;
  const sk = env.OSS_ACCESS_KEY_SECRET;
  if (!ak || !sk) {
    throw new Error("Missing OSS credentials in Worker secrets");
  }
  const nowSec = Math.floor(Date.now() / 1000);
  const expires = Math.ceil(nowSec / ttlWindowSec) * ttlWindowSec + ttlWindowSec;
  const stringToSign = `${method}\n\n\n${expires}\n/${bucket}/${objectKey}`;
  const signature = await hmacSha1Base64(sk, stringToSign);
  const encodedKey = objectKey.split("/").map(encodeURIComponent).join("/");
  return `${endpoint}/${encodedKey}?OSSAccessKeyId=${encodeURIComponent(ak)}&Expires=${expires}&Signature=${encodeURIComponent(signature)}`;
}

async function streamFromOss(request, env, ctx, relPath, cacheSeconds = 3600) {
  if (request.method !== "GET" && request.method !== "HEAD") {
    return new Response("Method Not Allowed", { status: 405, headers: { Allow: "GET, HEAD" } });
  }
  if (!ALLOWED_MEDIA_RE.test(relPath) || relPath.includes("..")) {
    return new Response("Forbidden", { status: 403 });
  }
  const prefix = (env.OSS_PREFIX || "demos/").replace(/^\/+/, "");
  const objectKey = `${prefix}${relPath}`;
  const ext = getExt(relPath);
  const rangeHeader = request.headers.get("Range");

  const cache = caches.default;
  const isCacheableSmall = ext === "png" || ext === "json" || ext === "html";
  const cacheKeyUrl = new URL(request.url);
  cacheKeyUrl.search = "";
  const cacheReq = new Request(cacheKeyUrl.toString(), { method: "GET" });

  if (isCacheableSmall && request.method === "GET" && !rangeHeader) {
    const cached = await cache.match(cacheReq);
    if (cached) return cached;
  }

  const isHead = request.method === "HEAD";
  const signedUrl = await buildSignedOssUrl(env, "GET", objectKey);

  const upstreamHeaders = new Headers();
  if (isHead) {
    upstreamHeaders.set("Range", "bytes=0-0");
  } else if (rangeHeader) {
    upstreamHeaders.set("Range", rangeHeader);
  }
  const ifNoneMatch = request.headers.get("If-None-Match");
  if (ifNoneMatch) upstreamHeaders.set("If-None-Match", ifNoneMatch);

  const upstream = await fetch(signedUrl, {
    method: "GET",
    headers: upstreamHeaders,
    cf: isHead ? undefined : { cacheEverything: true, cacheTtl: cacheSeconds },
  });

  if (!upstream.ok && upstream.status !== 206 && upstream.status !== 304) {
    console.error(JSON.stringify({ event: "oss_fetch_error", key: objectKey, status: upstream.status }));
    return new Response(upstream.status === 404 ? "Not Found" : "Upstream Error", {
      status: upstream.status === 404 ? 404 : 502,
    });
  }

  const headers = new Headers();
  headers.set("Content-Type", MIME_TYPES[ext] || upstream.headers.get("Content-Type") || "application/octet-stream");
  headers.set("Accept-Ranges", "bytes");
  headers.set("X-Content-Type-Options", "nosniff");
  if (ext === "html") {
    headers.set("X-Frame-Options", "SAMEORIGIN");
    headers.set("Referrer-Policy", "same-origin");
  } else {
    headers.set("Access-Control-Allow-Origin", "*");
  }

  for (const h of ["ETag", "Last-Modified"]) {
    const val = upstream.headers.get(h);
    if (val) headers.set(h, val);
  }
  headers.set("Cache-Control", `public, max-age=${cacheSeconds}, s-maxage=${cacheSeconds}`);

  if (isHead) {
    const cr = upstream.headers.get("Content-Range");
    const totalMatch = cr && cr.match(/\/(\d+)$/);
    const totalLen = totalMatch ? totalMatch[1] : upstream.headers.get("Content-Length");
    if (totalLen) headers.set("Content-Length", totalLen);
    if (upstream.body) ctx.waitUntil(upstream.body.cancel().catch(() => {}));
    return new Response(null, { status: upstream.status === 304 ? 304 : 200, headers });
  }

  for (const h of ["Content-Length", "Content-Range"]) {
    const val = upstream.headers.get(h);
    if (val) headers.set(h, val);
  }

  const resp = new Response(upstream.body, {
    status: upstream.status,
    headers,
  });

  if (isCacheableSmall && request.method === "GET" && !rangeHeader && upstream.status === 200) {
    ctx.waitUntil(cache.put(cacheReq, resp.clone()));
  }
  return resp;
}

export default {
  async fetch(request, env, ctx) {
    const url = new URL(request.url);
    const path = url.pathname;

    try {
      if (path === "/" || path === "/index.html") {
        return streamFromOss(request, env, ctx, "index.html", 60);
      }
      if (path === "/api/manifest") {
        return streamFromOss(request, env, ctx, "manifest.json", 30);
      }
      if (path === "/health") {
        const domain = env.PORTAL_DOMAIN || "skydive.traly.org";
        return new Response(JSON.stringify({ ok: true, service: "skydive-demos", domain }), {
          headers: { "Content-Type": "application/json; charset=utf-8", "Cache-Control": "no-store" },
        });
      }
      if (path.startsWith("/media/")) {
        const rel = path.slice("/media/".length);
        const ttl = rel.endsWith(".json") ? 300 : 3600;
        return streamFromOss(request, env, ctx, rel, ttl);
      }
      return new Response("Not Found", { status: 404 });
    } catch (err) {
      console.error(JSON.stringify({ event: "worker_exception", path, error: String(err) }));
      return new Response("Internal Server Error", { status: 500 });
    }
  },
};
