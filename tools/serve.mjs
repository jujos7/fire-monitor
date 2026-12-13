import {createServer} from "node:http";
import {createReadStream} from "node:fs";
import {stat} from "node:fs/promises";
import {resolve, sep, extname} from "node:path";
import {fileURLToPath, pathToFileURL} from "node:url";

const root = fileURLToPath(new URL("../", import.meta.url));
const prefix = "/fire-monitor/";
const types = {
    ".html": "text/html; charset=utf-8", ".css": "text/css", ".mjs": "text/javascript", ".js": "text/javascript",
    ".wasm": "application/wasm", ".json": "application/json", ".jpg": "image/jpeg",
    ".mp4": "video/mp4", ".webm": "video/webm",
};

export function serve(port = 0) {
    const server = createServer(async (request, response) => {
        try {
            const path = decodeURIComponent(new URL(request.url, "http://localhost").pathname);
            if (!path.startsWith(prefix)) throw new Error("Missing GitHub Pages prefix");
            const file = resolve(root, path.slice(prefix.length) || "index.html");
            if (!file.startsWith(resolve(root) + sep)) throw new Error("Invalid path");
            const info = await stat(file);
            if (!info.isFile()) throw new Error("Not a file");
            response.writeHead(200, {
                "Content-Type": types[extname(file)] || "application/octet-stream",
                "Content-Length": info.size,
            });
            createReadStream(file).pipe(response);
        } catch {
            response.writeHead(404).end();
        }
    });
    return new Promise((resolveListen, reject) => {
        server.once("error", reject);
        server.listen(port, "127.0.0.1", () => {
            resolveListen({server, url: `http://127.0.0.1:${server.address().port}${prefix}`});
        });
    });
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
    const {url} = await serve(Number(process.argv[2] ?? 8000));
    console.log(url);
}
