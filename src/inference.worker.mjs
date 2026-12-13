import {decodeMasks, letterbox, prepareTensor, rgbMask} from "./vision.mjs";

const assets = new URL("../assets/", import.meta.url);
let session;
let runtime;
let contract;
let input;
let inputValues;
let transform;

async function loadModel() {
    self.postMessage({type: "progress", label: "Loading inference runtime…"});
    runtime = await import(new URL("ort/ort.wasm.min.mjs", assets).href);
    runtime.env.wasm.numThreads = 1;
    runtime.env.wasm.proxy = false;
    runtime.env.wasm.wasmPaths = new URL("ort/", assets).href;
    const metadata = await fetch(new URL("fire-seg-320.json", assets));
    if (!metadata.ok) throw new Error(`Model metadata HTTP ${metadata.status}`);
    contract = await metadata.json();

    self.postMessage({type: "progress", label: "Downloading model…"});
    const response = await fetch(new URL("fire-seg-320.onnx", assets));
    if (!response.ok) throw new Error(`Model HTTP ${response.status}`);
    const size = Number(response.headers.get("content-length"));
    let bytes;
    if (size > 0 && response.body && !response.headers.get("content-encoding")) {
        bytes = new Uint8Array(size);
        const reader = response.body.getReader();
        let offset = 0;
        let last = -1;
        for (;;) {
            const {done, value} = await reader.read();
            if (done) break;
            bytes.set(value, offset);
            offset += value.length;
            const percent = Math.floor(offset * 10 / size) * 10;
            if (percent !== last) self.postMessage({type: "progress", label: `Downloading model… ${percent}%`});
            last = percent;
        }
        if (offset !== size) throw new Error("Incomplete model download");
    } else {
        bytes = new Uint8Array(await response.arrayBuffer());
    }
    const hash = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
    const hex = Array.from(hash, value => value.toString(16).padStart(2, "0")).join("");
    if (hex !== contract.onnxSha256) throw new Error("Model integrity check failed");
    self.postMessage({type: "progress", label: "Initializing WebAssembly…"});
    session = await runtime.InferenceSession.create(bytes, {executionProviders: ["wasm"]});
    if (session.inputNames[0] !== contract.input.name ||
        contract.outputs.some(output => !session.outputNames.includes(output.name))) {
        throw new Error("Model tensor names differ from the export");
    }
    const shape = contract.input.shape;
    inputValues = new Float32Array(shape.reduce((length, dimension) => length * dimension, 1));
    input = new runtime.Tensor("float32", inputValues, shape);
}

async function processFrame({id, mode, buffer, width, height, confidence}) {
    const start = performance.now();
    const pixels = new Uint8ClampedArray(buffer);
    const rgb = mode === "yolo" ? null : rgbMask(pixels);
    const rgbMs = performance.now() - start;
    let yolo = null;
    let inferenceMs = null;
    if (mode !== "rgb") {
        if (!session) throw new Error("Model is not ready");
        if (!transform || transform.width !== width || transform.height !== height) {
            transform = letterbox(width, height, contract.input.shape[2]);
        }
        prepareTensor(pixels, transform, inputValues);
        const inferenceStart = performance.now();
        const output = await session.run({[contract.input.name]: input});
        inferenceMs = performance.now() - inferenceStart;
        const [predictions, prototypes] = contract.outputs.map(({name, shape}) => {
            const tensor = output[name];
            if (!tensor || tensor.dims.join() !== shape.join()) throw new Error("Unexpected model tensor shape");
            return tensor;
        });
        yolo = decodeMasks(predictions, prototypes, transform, confidence);
    }
    const transfer = [rgb?.buffer, yolo?.mask.buffer].filter(Boolean);
    self.postMessage({type: "result", id, width, height, rgb, yolo,
        inferenceMs, rgbMs, processingMs: performance.now() - start}, transfer);
}

self.onmessage = async ({data}) => {
    try {
        if (data.type === "load") {
            await loadModel();
            self.postMessage({type: "ready"});
        } else {
            await processFrame(data);
        }
    } catch (error) {
        self.postMessage({type: "error", phase: data.type, id: data.id, message: error.message});
    }
};
