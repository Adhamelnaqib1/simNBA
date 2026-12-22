// Static file server for the e2e run. It serves the exported site (web/out) the way a host does:
// folder URLs get index.html, missing files get 404.html, and each file gets its content type.
// Standard library only. It replaces `python3 -m http.server`, whose listen backlog of 5 reset
// connections when many requests arrived at once.
//
// Usage: node tests/e2e/server.mjs <folder> <port>

import { createReadStream } from "node:fs";
import { realpath, stat } from "node:fs/promises";
import { createServer } from "node:http";
import { extname, join, resolve, sep } from "node:path";
import { pipeline } from "node:stream";

const HOST = "127.0.0.1";
// The OS caps the backlog (kern.ipc.somaxconn is 128 on macOS); asking for more costs nothing.
const LISTEN_BACKLOG = 1024;
// Clients close an idle keep-alive socket after a few seconds (Chrome after about 10). The
// server must outlast them: if it closes first, a request sent on that socket at the same moment
// is reset, which the browser reports as ERR_CONNECTION_RESET.
const KEEP_ALIVE_MS = 65_000;
const HEADERS_MS = 66_000;

const CONTENT_TYPES = new Map([
  [".html", "text/html; charset=utf-8"],
  [".js", "text/javascript; charset=utf-8"],
  [".css", "text/css; charset=utf-8"],
  [".json", "application/json; charset=utf-8"],
  [".svg", "image/svg+xml"],
  [".woff2", "font/woff2"],
  [".txt", "text/plain; charset=utf-8"],
  [".png", "image/png"],
  [".ico", "image/x-icon"],
]);
const FALLBACK_TYPE = "application/octet-stream";

/** A request the server refuses on purpose; the status and message go back to the client. */
class HttpError extends Error {
  constructor(status, message) {
    super(message);
    this.status = status;
  }
}

/** True when target is root itself or lies inside it. */
function isInside(root, target) {
  return target === root || target.startsWith(root + sep);
}

/**
 * Maps a request target to the file that answers it. A folder URL without its trailing slash
 * gets a redirect, so relative links on the page keep working. Throws HttpError for a target
 * that cannot be a path.
 */
async function locate(root, target) {
  const pathname = target.split(/[?#]/, 1)[0];
  if (!pathname.startsWith("/")) throw new HttpError(400, "Bad request");
  let decoded;
  try {
    decoded = decodeURIComponent(pathname);
  } catch {
    throw new HttpError(400, "Bad request: malformed escape");
  }
  if (decoded.includes("\0")) throw new HttpError(400, "Bad request: NUL byte");
  // "//host" and backslashes make a browser read the path as another host, so a redirect built
  // from them could leave the site. Refused here, raw or escaped, before any redirect is made.
  const hostLike = /^\/\//.test(pathname) || pathname.includes("\\");
  if (hostLike || decoded.startsWith("//") || decoded.includes("\\")) {
    throw new HttpError(400, "Bad request: path starts with // or holds a backslash");
  }
  const file = resolve(root, decoded.slice(1));
  if (!isInside(root, file)) throw new HttpError(404, "Not found");
  if (decoded.endsWith("/")) return { file: join(file, "index.html") };
  const info = await stat(file).catch(() => null);
  if (info?.isDirectory()) return { redirect: `${pathname}/` };
  return { file };
}

/**
 * Finds a regular file to send. realpath catches a symlink that points out of the folder. Returns
 * null for anything missing, outside the folder, or not a file.
 */
async function servable(realRoot, file) {
  const real = await realpath(file).catch(() => null);
  if (real === null || !isInside(realRoot, real)) return null;
  const info = await stat(real);
  return info.isFile() ? { path: real, size: info.size } : null;
}

function sendText(req, res, status, message, headers = {}) {
  res.writeHead(status, {
    "Content-Type": "text/plain; charset=utf-8",
    "Content-Length": Buffer.byteLength(message),
    ...headers,
  });
  res.end(req.method === "HEAD" ? undefined : message);
}

function sendFile(req, res, status, found) {
  const type = CONTENT_TYPES.get(extname(found.path).toLowerCase()) ?? FALLBACK_TYPE;
  res.writeHead(status, { "Content-Type": type, "Content-Length": found.size });
  if (req.method === "HEAD") {
    res.end();
    return;
  }
  // pipeline destroys both ends on an error, and an aborted client ends it too. Either way the
  // error is logged and the server keeps running.
  pipeline(createReadStream(found.path), res, (error) => {
    if (error) report(error);
  });
}

/** Sends the site's 404 page when there is one, a plain 404 otherwise. */
async function sendNotFound(req, res, root, realRoot) {
  const page = await servable(realRoot, join(root, "404.html"));
  if (page) sendFile(req, res, 404, page);
  else sendText(req, res, 404, "Not found");
}

async function respond(req, res, root, realRoot, target) {
  if (target.redirect) {
    res.writeHead(301, { Location: target.redirect });
    res.end();
    return;
  }
  const found = await servable(realRoot, target.file);
  if (found) sendFile(req, res, 200, found);
  else await sendNotFound(req, res, root, realRoot);
}

function report(error) {
  console.error(`server: ${error instanceof Error ? error.message : String(error)}`);
}

function createHandler(root, realRoot) {
  return async (req, res) => {
    if (req.method !== "GET" && req.method !== "HEAD") {
      sendText(req, res, 405, "Method not allowed", { Allow: "GET, HEAD" });
      return;
    }
    try {
      await respond(req, res, root, realRoot, await locate(root, req.url ?? ""));
    } catch (error) {
      if (error instanceof HttpError) {
        sendText(req, res, error.status, error.message);
        return;
      }
      report(error);
      if (res.headersSent) res.destroy();
      else sendText(req, res, 500, "Internal error");
    }
  };
}

/** Prints the error and exits. The exit waits for the write, so a piped message is not cut off. */
function fail(message, code = 1) {
  process.stderr.write(`server: ${message}\n`, () => process.exit(code));
}

async function main(args) {
  const [folder, portText] = args;
  if (folder === undefined || portText === undefined) {
    return fail("usage: node tests/e2e/server.mjs <folder> <port>", 2);
  }
  const port = Number(portText);
  if (!Number.isInteger(port) || port < 0 || port > 65535) {
    return fail(`port must be a whole number from 0 to 65535, got "${portText}"`, 2);
  }
  const root = resolve(folder);
  const info = await stat(root).catch(() => null);
  if (!info) return fail(`folder ${root} does not exist`);
  if (!info.isDirectory()) return fail(`folder ${root} is not a directory`);
  // An empty folder (web/out before the build) would otherwise answer every request with 404
  // and leave the e2e run waiting for its server until Playwright's timeout.
  if (!(await stat(join(root, "index.html")).catch(() => null))) {
    return fail(`no index.html in ${root}, run npm run build first`);
  }
  const realRoot = await realpath(root);

  const server = createServer(createHandler(root, realRoot));
  server.keepAliveTimeout = KEEP_ALIVE_MS;
  server.headersTimeout = HEADERS_MS;
  server.on("error", (error) => {
    const message =
      error.code === "EADDRINUSE" ? `port ${port} is already in use on ${HOST}` : error.message;
    fail(message);
  });
  server.listen({ host: HOST, port, backlog: LISTEN_BACKLOG }, () => {
    const address = server.address();
    const bound = typeof address === "object" && address ? address.port : port;
    console.log(`listening on http://${HOST}:${bound}, serving ${root}`);
  });
}

main(process.argv.slice(2)).catch((error) => fail(error.message));
