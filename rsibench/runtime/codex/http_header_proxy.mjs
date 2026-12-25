import http from "node:http";
import https from "node:https";

const upstreamBase = process.env.RSIBENCH_CODEX_UPSTREAM?.replace(/\/$/, "");
const upstreamModel = process.env.RSIBENCH_CODEX_UPSTREAM_MODEL || "";
const port = Number(process.env.RSIBENCH_CODEX_PROXY_PORT || "18992");

if (!upstreamBase || !/^https?:\/\//.test(upstreamBase)) {
  throw new Error("RSIBENCH_CODEX_UPSTREAM must be an absolute HTTP(S) URL");
}

const server = http.createServer((request, response) => {
  if (request.method === "GET" && request.url === "/health") {
    response.writeHead(200, { "content-type": "application/json" });
    response.end('{"status":"ok"}\n');
    return;
  }

  const suffix = (request.url || "/").replace(/^\/v1(?=\/|$)/, "");
  const target = new URL(upstreamBase + (suffix || "/"));
  const headers = { ...request.headers };
  delete headers.host;
  delete headers.session_id;
  delete headers.thread_id;

  const transport = target.protocol === "https:" ? https : http;
  const forward = (body) => {
    if (body !== undefined) {
      delete headers["transfer-encoding"];
      headers["content-length"] = Buffer.byteLength(body);
    }
    const forwarded = transport.request(
      target,
      { method: request.method, headers },
      (upstreamResponse) => {
        response.writeHead(upstreamResponse.statusCode || 502, upstreamResponse.headers);
        upstreamResponse.pipe(response);
      },
    );
    forwarded.on("error", (error) => {
      if (!response.headersSent) {
        response.writeHead(502, { "content-type": "application/json" });
      }
      response.end(JSON.stringify({ error: { message: error.message } }));
    });
    if (body === undefined) {
      request.pipe(forwarded);
    } else {
      forwarded.end(body);
    }
  };

  if (upstreamModel && request.method === "POST" && suffix === "/responses") {
    const chunks = [];
    request.on("data", (chunk) => chunks.push(chunk));
    request.on("end", () => {
      try {
        const payload = JSON.parse(Buffer.concat(chunks).toString("utf8"));
        payload.model = upstreamModel;
        forward(JSON.stringify(payload));
      } catch (error) {
        response.writeHead(400, { "content-type": "application/json" });
        response.end(JSON.stringify({ error: { message: `invalid JSON: ${error.message}` } }));
      }
    });
    return;
  }

  forward(undefined);
});

server.listen(port, "127.0.0.1");
