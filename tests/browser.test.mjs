import assert from "node:assert/strict";
import {after, before, test} from "node:test";
import {readFile} from "node:fs/promises";
import {fileURLToPath} from "node:url";
import {chromium, webkit} from "playwright";
import {serve} from "../tools/serve.mjs";

const fixture = name => fileURLToPath(new URL(`./fixtures/${name}`, import.meta.url));
const referencePath = process.env.FIRE_REFERENCE;
let host;
before(async () => { host = await serve(); });
after(() => host?.server.close());

async function open(browserType, run, options) {
    const browser = await browserType.launch(options);
    try {
        const page = await browser.newPage({viewport: {width: 390, height: 844}, deviceScaleFactor: 2, hasTouch: true});
        const errors = [];
        page.on("pageerror", error => errors.push(error.message));
        await run(page);
        assert.deepEqual(errors, []);
    } finally {
        await browser.close();
    }
}

const text = (page, selector) => page.locator(selector).textContent();
async function waitText(page, selector, expected) {
    try {
        await page.waitForFunction(([selector, expected]) =>
            document.querySelector(selector)?.textContent.includes(expected), [selector, expected], {timeout: 10_000});
    } catch (error) {
        throw new Error(`Expected "${expected}" in ${selector}. Saw "${await text(page, selector)}".`, {cause: error});
    }
}

for (const [name, browser] of Object.entries({Chromium: chromium, WebKit: webkit})) {
    test(`${name}: mobile layout, static Pages paths, RGB and YOLO on local images`, {timeout: 45_000}, async t => {
        await open(browser, async page => {
            const requests = [];
            page.on("request", request => requests.push([request.url(), request.method()]));
            await page.goto(host.url);
            assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
            await page.locator("#file").setInputFiles(fixture("fire.jpg"));
            await waitText(page, "#camera-status", "Local image");
            await page.waitForFunction(() => Number.parseFloat(document.querySelector("#total").textContent) > 0);
            const handle = await page.locator('[data-edge="top"]').boundingBox();
            await page.mouse.move(handle.x + handle.width / 2, handle.y + handle.height / 2);
            await page.mouse.down();
            await page.mouse.move(handle.x + handle.width / 2, handle.y + handle.height / 2 + 25);
            await page.mouse.up();
            assert.ok(Number.parseFloat(await text(page, "#top-value")) > 30);
            await page.locator("#mode").selectOption("compare");
            await waitText(page, "#model-status", "Ready");
            await waitText(page, "#comparison", "RGB on the same frame");
            assert.ok(Number.parseFloat(await text(page, "#total")) > 0);
            assert.ok(Number.parseFloat(await text(page, "#score")) > 35);
            t.diagnostic(`First YOLO run ${await text(page, "#latency")}`);
            await page.locator("#comparison-mask").selectOption("rgb");
            await page.locator("#show-mask").uncheck();
            assert.equal(await page.locator("#overlay").evaluate(canvas =>
                canvas.getContext("2d").getImageData(0, 0, canvas.width, canvas.height).data.some(Boolean)), false);
            await page.locator("#mode").selectOption("yolo");
            await page.locator("#file").setInputFiles(fixture("no-fire.jpg"));
            await waitText(page, "#status", "No flames detected");
            assert.equal(await text(page, "#total"), "0.00%");
            for (const [url, method] of requests.filter(([url]) => url.startsWith("http"))) {
                assert.ok(url.startsWith(host.url), url);
                assert.equal(method, "GET");
            }
            assert.ok(requests.some(([url]) => url.endsWith(".onnx")));
            assert.ok(requests.some(([url]) => url.endsWith(".wasm")));
        });
    });

    test(`${name}: failed model load is explicit, retry works, camera denial is explicit`, {timeout: 45_000}, async () => {
        await open(browser, async page => {
            await page.addInitScript(() => {
                Object.defineProperty(navigator, "mediaDevices", {value: {
                    getUserMedia: async () => { throw new DOMException("Denied", "NotAllowedError"); },
                    enumerateDevices: async () => [],
                    addEventListener() {},
                }});
            });
            await page.route("**/*.onnx", route => route.fulfill({status: 404}));
            await page.goto(host.url);
            await page.locator("#start").click();
            await waitText(page, "#detail", "Camera permission denied");
            await page.locator("#file").setInputFiles(fixture("fire.jpg"));
            await page.locator("#mode").selectOption("yolo");
            await waitText(page, "#status", "Model unavailable");
            assert.equal(await text(page, "#algorithm"), "YOLO segmentation");
            assert.equal(await text(page, "#total"), "—");
            await page.unroute("**/*.onnx");
            await page.locator("#retry").click();
            await waitText(page, "#model-status", "Ready");
            await page.waitForFunction(() => Number.parseFloat(document.querySelector("#total").textContent) > 0);
        });
    });

    test(`${name}: local video plays, pauses, seeks, replays and compares detectors`, {timeout: 30_000}, async t => {
        await open(browser, async page => {
            await page.goto(host.url);
            const filename = name === "WebKit" ? "fire-test.mp4" : "fire-test.webm";
            if (name === "WebKit" && !await canDecodeBlob(page, filename)) {
                await page.locator("#file").setInputFiles(fixture(filename));
                await waitText(page, "#detail", "could not decode this local file");
                t.skip("This WebKit build rejects the MP4 Blob independently of the app");
                return;
            }
            await exerciseVideo(page, filename);
        });
    });

    test(`${name}: WASM numerical parity against Python`, {skip: !referencePath, timeout: 45_000}, async t => {
        const cases = JSON.parse(await readFile(referencePath, "utf8"));
        await open(browser, async page => {
            await page.goto(host.url);
            const results = await page.evaluate(async cases => {
                const {letterbox, prepareTensor} = await import("./src/vision.mjs");
                const asBytes = value => Uint8Array.from(atob(value), character => character.charCodeAt(0));
                const worker = new Worker("./src/inference.worker.mjs", {type: "module"});
                function request(payload, expected, transfer = []) {
                    return new Promise((resolve, reject) => {
                        worker.onmessage = ({data}) => {
                            if (data.type === "error") reject(new Error(data.message));
                            if (data.type === expected) resolve(data);
                        };
                        worker.onerror = event => reject(new Error(event.message));
                        worker.postMessage(payload, transfer);
                    });
                }
                await request({type: "load"}, "ready");
                const results = [];
                for (const [name, testCase] of Object.entries(cases)) {
                    const {width, height} = testCase;
                    const rgba = asBytes(testCase.rgba);
                    const cpuInput = new Float32Array(asBytes(testCase.input).buffer);
                    const jsInput = prepareTensor(rgba, letterbox(width, height, 320));
                    const inputError = jsInput.reduce((max, value, index) =>
                        Math.max(max, Math.abs(value - cpuInput[index])), 0);
                    const descriptor = {type: "frame", mode: "yolo", width, height, confidence: 0.35};
                    const {yolo} = await request({...descriptor, buffer: rgba.buffer}, "result", [rgba.buffer]);
                    const expected = asBytes(testCase.mask);
                    let union = 0;
                    let overlap = 0;
                    for (let i = 0; i < expected.length; i++) {
                        union += expected[i] || yolo.mask[i];
                        overlap += expected[i] && yolo.mask[i];
                    }
                    results.push({name, inputError, iou: union ? overlap / union : 1,
                        area: yolo.mask.reduce((sum, value) => sum + value, 0) / yolo.mask.length,
                        confidence: yolo.confidence});
                }
                const {width, height, rgba} = cases.fire;
                const durations = [];
                const pipelines = [];
                for (let i = 0; i < 12; i++) {
                    const buffer = asBytes(rgba).buffer;
                    const result = await request({type: "frame", mode: "yolo", width, height,
                        confidence: 0.35, buffer}, "result", [buffer]);
                    durations.push(result.inferenceMs);
                    pipelines.push(result.processingMs);
                }
                worker.terminate();
                return {results, durations, pipelines};
            }, cases);
            for (const result of results.results) {
                const expected = cases[result.name];
                assert.ok(result.inputError <= 1 / 255 + 1e-6, JSON.stringify(result));
                assert.ok(result.iou >= 0.98, JSON.stringify(result));
                assert.ok(Math.abs(result.area - expected.area) <= 0.002, JSON.stringify(result));
                if (expected.confidence === null) assert.equal(result.confidence, null);
                else assert.ok(Math.abs(result.confidence - expected.confidence) <= 0.01, JSON.stringify(result));
                t.diagnostic(`${result.name}: IoU ${result.iou.toFixed(5)}, area ${(result.area * 100).toFixed(3)}%, max input deviation ${result.inputError.toFixed(6)}`);
            }
            const timings = (times) => {
                const sorted = times.toSorted((a, b) => a - b);
                const median = (sorted[5] + sorted[6]) / 2;
                return `${median.toFixed(1)} ms median, ${sorted[0].toFixed(1)}–${sorted[11].toFixed(1)} ms`;
            };
            t.diagnostic(`12 warm runs: WASM ${timings(results.durations)}; worker pipeline ${timings(results.pipelines)}`);
        });
    });
}

async function canDecodeBlob(page, fixtureName) {
    return page.evaluate(async name => {
        const blob = await (await fetch(`./tests/fixtures/${name}`)).blob();
        const url = URL.createObjectURL(blob);
        const video = document.createElement("video");
        video.muted = true;
        video.playsInline = true;
        try {
            return await new Promise(resolve => {
                const timer = setTimeout(() => resolve(false), 3500);
                video.onloadeddata = () => { clearTimeout(timer); resolve(true); };
                video.onerror = () => { clearTimeout(timer); resolve(false); };
                video.src = url;
            });
        } finally {
            URL.revokeObjectURL(url);
        }
    }, fixtureName);
}

async function exerciseVideo(page, filename) {
    await page.locator("#file").setInputFiles(fixture(filename));
    await page.locator("#playback").waitFor({timeout: 9500});
    await page.locator("#mode").selectOption("compare");
    await waitText(page, "#comparison", "RGB on the same frame");
    await page.locator("#play").click();
    await waitText(page, "#play", "Pause video");
    await page.waitForFunction(() => Number.parseFloat(document.querySelector("#rate").textContent) > 0);
    await page.locator("#play").click();
    await waitText(page, "#play", "Play video");
    await page.locator("#seek").evaluate(input => {
        input.value = 2.5;
        input.dispatchEvent(new Event("change"));
    });
    await page.waitForFunction(() => {
        const video = document.querySelector("#video");
        return !video.seeking && Math.abs(video.currentTime - 2.5) < 0.1;
    });
    await waitText(page, "#comparison", "RGB on the same frame");
    await page.locator("#replay").click();
    await page.waitForFunction(() => {
        const video = document.querySelector("#video");
        return !video.paused && video.currentTime < 1;
    });
}

test("Google Chrome: H.264 MP4 local playback and comparison",
    {skip: !process.env.FIRE_TEST_CHROME, timeout: 30_000}, async () => {
        await open(chromium, async page => {
            await page.goto(host.url);
            await exerciseVideo(page, "fire-test.mp4");
        }, {channel: "chrome"});
    });

test("Chromium: live alarm, frame stall, hidden page and camera disconnection", {timeout: 30_000}, async () => {
    await open(chromium, async page => {
        await page.addInitScript(() => {
            const play = OscillatorNode.prototype.start;
            window.beeps = 0;
            OscillatorNode.prototype.start = function (...args) {
                window.beeps++;
                return play.apply(this, args);
            };
            navigator.mediaDevices.getUserMedia = async () => {
                const canvas = document.createElement("canvas");
                canvas.width = 160;
                canvas.height = 120;
                const context = canvas.getContext("2d");
                const stream = canvas.captureStream(0);
                const [track] = stream.getTracks();
                let i = 0;
                const timer = setInterval(() => {
                    context.fillStyle = i++ % 2 ? "#ffa200" : "#f09000";
                    context.fillRect(0, 0, 160, 120);
                    track.requestFrame();
                }, 70);
                window.mockCamera = {stall: () => clearInterval(timer), end: () => track.stop()};
                return stream;
            };
        });
        await page.goto(host.url);
        await page.locator("#test-alarm").click();
        await page.waitForFunction(() => window.beeps === 1);
        await waitText(page, "#audio-status", "Enabled");
        await page.locator("#start").click();
        await waitText(page, "#status", "Visual limit exceeded");
        await waitText(page, "#status", "Alarm active");
        assert.ok(await page.evaluate(() => window.beeps >= 2));
        await page.evaluate(() => {
            Object.defineProperty(document, "hidden", {configurable: true, value: true});
            document.dispatchEvent(new Event("visibilitychange"));
        });
        await waitText(page, "#status", "Monitoring interrupted");
        assert.equal(await text(page, "#total"), "—");
        await page.evaluate(() => {
            delete document.hidden;
            document.dispatchEvent(new Event("visibilitychange"));
        });
        await waitText(page, "#status", "Alarm active");
        await page.evaluate(() => window.mockCamera.stall());
        await waitText(page, "#status", "Monitoring interrupted");
        await page.evaluate(() => window.mockCamera.end());
        await waitText(page, "#status", "Camera disconnected");
        await page.locator("#stop").click();
        await waitText(page, "#status", "Monitoring off");
    });
});
