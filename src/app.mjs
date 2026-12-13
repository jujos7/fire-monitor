import {frameSize, measureMask} from "./vision.mjs";
import {alarmFilter, cameraError, frameHealth} from "./monitor.mjs";
import {areaChart} from "./chart.mjs";

const $ = id => document.getElementById(id);
const video = $("video");
const image = $("image");
const viewport = $("viewport");
const canvas = $("overlay");
const overlay = canvas.getContext("2d");
const frame = document.createElement("canvas");
const capture = frame.getContext("2d", {willReadFrequently: true});
const chart = areaChart($("chart"));
const alarm = alarmFilter();
const modes = {rgb: "RGB segmentation", yolo: "YOLO segmentation", compare: "RGB + YOLO"};
const bounds = {top: 30, bottom: 100, left: 15, right: 85};
const empty = "—";
const WORKER_TIMEOUT = 12_000;
let audio;
let nextBeep = 0;
let tone;
let stream;
let track;
let fileURL;
let kind = "none";
let sourceProblem = "";
let opening = false;
let sourceId = 0;
let worker;
let modelState = "idle";
let modelProblem = "";
let workerProblem = "";
let job;
let serial = 0;
let revision = 0;
let modelStarted = 0;
let lastFrame = 0;
let frameTime = -1;
let lastIdentity = -1;
let frameSequence = 0;
let videoFrameRequest;
let lastRequested = -Infinity;
let latest;
let maskImage;
let rate = 0;
let lastResult = 0;
let refreshStill = false;
let lastChartRender = 0;
let wasInterrupted = "";

const number = id => Number($(id).value);
const mode = () => $("mode").value;
const threshold = () => number("threshold");
const pct = value => `${value.toFixed(2)}%`;
const needsModel = () => mode() !== "rgb";
const isMoving = () => kind === "camera" || (kind === "video" && !video.paused && !video.ended);
const hasFrameCallback = typeof video.requestVideoFrameCallback === "function";

function setText(id, value) {
    if ($(id).textContent !== value) $(id).textContent = value;
}

function status(title, detail, tone) {
    setText("status", title);
    setText("detail", detail);
    $("state").dataset.tone = tone;
}

function sourceStatus(text) {
    setText("camera-status", text);
}

function setModel(state, label, problem = "") {
    modelState = state;
    modelProblem = problem;
    setText("model-status", label);
    $("retry").hidden = !needsModel() || state !== "error";
}

function stopTone() {
    if (tone) {
        tone.stop();
        tone = null;
    }
}

function sound() {
    if (audio?.state !== "running" || document.hidden) return;
    stopTone();
    const now = audio.currentTime;
    const oscillator = audio.createOscillator();
    const gain = audio.createGain();
    oscillator.frequency.value = 880;
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.16, now + 0.025);
    gain.gain.linearRampToValueAtTime(0, now + 0.35);
    oscillator.connect(gain).connect(audio.destination);
    oscillator.onended = () => {
        oscillator.disconnect();
        gain.disconnect();
        if (tone === oscillator) tone = null;
    };
    tone = oscillator;
    oscillator.start();
    oscillator.stop(now + 0.36);
}

async function enableAudio() {
    try {
        if (!audio) {
            const Context = window.AudioContext || window.webkitAudioContext;
            if (!Context) throw new Error("Web Audio unavailable");
            audio = new Context();
            audio.onstatechange = updateAudioLabel;
        }
        setText("audio-status", "Enabling…");
        await audio.resume();
        updateAudioLabel();
    } catch {
        setText("audio-status", "Unavailable in this browser");
    }
}

function updateAudioLabel() {
    setText("audio-status", audio.state === "running" ? "Enabled" : "Tap Test alarm to enable");
}

function resetReadings(clearChart = false) {
    revision++;
    latest = null;
    rate = 0;
    lastResult = 0;
    lastIdentity = -1;
    lastRequested = -Infinity;
    refreshStill = true;
    alarm.reset();
    nextBeep = 0;
    stopTone();
    if (clearChart) chart.clear();
    else chart.add(performance.now(), {}, null);
    overlay.clearRect(0, 0, canvas.width, canvas.height);
    for (const key of ["total", "outside", "height", "score", "latency", "rate"]) setText(key, empty);
    setText("comparison", "");
}

function resetSource() {
    sourceId++;
    opening = false;
    kind = "none";
    sourceProblem = "";
    wasInterrupted = "";
    if (videoFrameRequest !== undefined) video.cancelVideoFrameCallback(videoFrameRequest);
    videoFrameRequest = undefined;
    track = null;
    stream?.getTracks().forEach(item => item.stop());
    stream = null;
    video.pause();
    video.srcObject = null;
    video.removeAttribute("src");
    video.load();
    image.removeAttribute("src");
    if (fileURL) URL.revokeObjectURL(fileURL);
    fileURL = null;
    frameTime = -1;
    frameSequence = 0;
    lastFrame = performance.now();
    video.hidden = image.hidden = canvas.hidden = $("region").hidden = $("playback").hidden = true;
    $("empty").hidden = false;
    $("stop").disabled = true;
    $("start").disabled = false;
    viewport.style.aspectRatio = "";
    viewport.style.removeProperty("--preview-max");
    resetReadings(true);
    sourceStatus("Camera off");
}

function showPreview(element, width, height) {
    if (!width || !height) return;
    viewport.style.aspectRatio = `${width} / ${height}`;
    viewport.style.setProperty("--preview-max", `${540 * width / height}px`);
    element.hidden = false;
    $("empty").hidden = true;
    canvas.hidden = false;
    $("region").hidden = false;
    drawRegion();
}

function observeVideo(id) {
    if (!hasFrameCallback) return;
    function onFrame(now) {
        if (id !== sourceId) return;
        lastFrame = now;
        frameSequence++;
        videoFrameRequest = video.requestVideoFrameCallback(onFrame);
    }
    videoFrameRequest = video.requestVideoFrameCallback(onFrame);
}

async function discoverCameras() {
    const device = $("camera").value;
    try {
        const cameras = (await navigator.mediaDevices.enumerateDevices())
            .filter(item => item.kind === "videoinput" && item.deviceId);
        $("camera").length = 1;
        cameras.forEach((item, index) => {
            $("camera").add(new Option(item.label || `Camera ${index + 1}`, item.deviceId));
        });
        if (cameras.some(item => item.deviceId === device)) $("camera").value = device;
    } catch {
        // The rear-camera preference works without enumeration permission.
    }
}

async function startCamera() {
    resetSource();
    const id = sourceId;
    kind = "camera";
    opening = true;
    $("start").disabled = true;
    $("stop").disabled = false;
    sourceStatus("Requesting camera");
    status("Starting camera", "Allow camera access when prompted.", "idle");
    void enableAudio();
    try {
        if (!navigator.mediaDevices?.getUserMedia) throw new Error("Camera access requires HTTPS or localhost.");
        const selected = $("camera").value;
        const constraints = selected ? {deviceId: {exact: selected}} : {facingMode: {ideal: "environment"}};
        const incoming = await navigator.mediaDevices.getUserMedia({
            video: {...constraints, width: {ideal: 640}, height: {ideal: 480}}, audio: false,
        });
        if (id !== sourceId) {
            incoming.getTracks().forEach(item => item.stop());
            return;
        }
        stream = incoming;
        track = incoming.getVideoTracks()[0];
        video.srcObject = incoming;
        await video.play();
        if (id !== sourceId) return;
        opening = false;
        lastFrame = performance.now();
        showPreview(video, video.videoWidth, video.videoHeight);
        observeVideo(id);
        void discoverCameras();
    } catch (error) {
        if (id !== sourceId) return;
        resetSource();
        sourceProblem = cameraError(error);
        sourceStatus("Camera unavailable");
    }
}

function loadFile(file) {
    resetSource();
    kind = file.type.startsWith("image/") ? "image" : "video";
    sourceStatus(kind === "image" ? "Loading local image" : "Loading local video");
    fileURL = URL.createObjectURL(file);
    if (kind === "image") image.src = fileURL;
    else video.src = fileURL;
}

function failFile() {
    if (kind !== "video" && kind !== "image") return;
    resetSource();
    sourceProblem = "The browser could not decode this local file. Try a JPEG, PNG, H.264 MP4, or WebM.";
    sourceStatus("File unavailable");
}

function terminateWorker() {
    worker?.terminate();
    worker = null;
    job = null;
}

function workerFailure(message, loading = false) {
    terminateWorker();
    if (needsModel() || modelState === "ready" || loading) {
        setModel("error", "Unavailable", message);
    }
    workerProblem = needsModel() ? "" : message;
    resetReadings();
}

function ensureWorker() {
    if (worker) return;
    const instance = new Worker(new URL("./inference.worker.mjs", import.meta.url), {type: "module"});
    worker = instance;
    instance.onerror = event => {
        if (worker === instance) workerFailure(event.message || "Inference worker could not start.");
    };
    instance.onmessage = ({data}) => {
        if (worker !== instance) return;
        if (data.type === "progress") setModel("loading", data.label);
        if (data.type === "ready") {
            setModel("ready", "Ready · WASM");
            refreshStill = true;
        }
        if (data.type === "error") workerFailure(data.message, data.phase === "load");
        if (data.type === "result") {
            const pending = job;
            job = null;
            if (pending?.id === data.id && pending.revision === revision && !document.hidden &&
                !interruption(performance.now())) displayResult(data, pending.started);
        }
    };
}

function beginModel() {
    if (modelState === "loading" || modelState === "ready") return;
    setModel("loading", "Starting…");
    modelStarted = performance.now();
    try {
        ensureWorker();
        worker.postMessage({type: "load"});
    } catch (error) {
        workerFailure(error.message, true);
    }
}

function drawRegion() {
    const region = $("region");
    region.style.left = `${bounds.left}%`;
    region.style.top = `${bounds.top}%`;
    region.style.width = `${bounds.right - bounds.left}%`;
    region.style.height = `${bounds.bottom - bounds.top}%`;
}

function updateBoundary(edge, value) {
    const opposite = {top: "bottom", bottom: "top", left: "right", right: "left"}[edge];
    const lower = edge === "top" || edge === "left";
    bounds[edge] = lower ? Math.max(0, Math.min(value, bounds[opposite] - 5)) :
        Math.min(100, Math.max(value, bounds[opposite] + 5));
    $(edge).value = bounds[edge];
    setText(`${edge}-value`, `${bounds[edge]}%`);
    drawRegion();
    resetAlarmSettings();
    if (latest) renderMeasurements(latest);
}

function resetAlarmSettings() {
    alarm.reset();
    revision++;
    refreshStill = true;
    lastIdentity = -1;
    nextBeep = 0;
    stopTone();
    if (latest) latest.alert = null;
}

function renderMeasurements(result) {
    const {width, height, rgb, yolo, inferenceMs, rgbMs} = result;
    const primary = yolo?.mask ?? rgb;
    const view = mode() === "compare" && $("comparison-mask").value === "rgb" ? rgb : primary;
    if (canvas.width !== width || canvas.height !== height || !maskImage) {
        canvas.width = width;
        canvas.height = height;
        maskImage = overlay.createImageData(width, height);
    }
    const draw = $("show-mask").checked;
    const metrics = measureMask(primary, width, height, bounds, draw && view === primary ? maskImage.data : null);
    const comparison = yolo && rgb ? measureMask(rgb, width, height, bounds,
        draw && view === rgb ? maskImage.data : null) : null;
    if (draw) overlay.putImageData(maskImage, 0, 0);
    else overlay.clearRect(0, 0, width, height);
    setText("total", pct(metrics.total));
    setText("outside", pct(metrics.outside));
    setText("height", pct(metrics.height));
    setText("score", yolo?.confidence == null ? empty : pct(yolo.confidence * 100));
    setText("latency", `${(inferenceMs ?? rgbMs).toFixed(1)} ms`);
    setText("rate", rate ? `${rate.toFixed(1)} Hz` : empty);
    if (comparison) setText("comparison",
        `RGB on the same frame · total ${pct(comparison.total)} · outside ${pct(comparison.outside)}`);
    return {metrics, comparison};
}

function displayResult(result, at) {
    const now = performance.now();
    if (lastResult && now > lastResult && isMoving()) {
        const measured = 1000 / (now - lastResult);
        rate = rate ? rate * 0.7 + measured * 0.3 : measured;
    } else rate = 0;
    lastResult = now;
    const {metrics, comparison} = renderMeasurements(result);
    // Slow or stale results cannot advance persistence across a monitoring gap.
    const maximumGap = Math.max(1500, 2500 / number("frequency"));
    const alert = kind === "camera" && now - at <= maximumGap
        ? alarm.update(metrics.outside, at, threshold(), number("persistence") * 1000, maximumGap)
        : {exceeded: metrics.outside >= threshold(), active: false};
    latest = {...result, metrics, alert, at};
    if (!alert.active) stopTone();
    if (alert.active && now >= nextBeep && audio?.state === "running") {
        sound();
        nextBeep = now + 1300;
    }
    chart.add(now, metrics, comparison?.outside);
}

function interruption(now) {
    if (kind === "none") return "";
    if (kind === "camera" && track?.readyState === "ended") return "disconnected";
    if (document.hidden) return "hidden";
    if (opening) return "";
    return frameHealth({now, lastFrame, running: isMoving(), muted: track?.muted}) === "interrupted" ? "video" : "";
}

function displayStatus(now) {
    const interrupted = interruption(now);
    if (interrupted) {
        if (wasInterrupted !== interrupted) resetReadings();
        wasInterrupted = interrupted;
        if (interrupted === "disconnected") {
            sourceStatus("Camera disconnected");
            status("Camera disconnected", "Start the camera again to resume.", "error");
        } else {
            sourceStatus(interrupted === "video" ? "Video interrupted" : "Page hidden");
            status("Monitoring interrupted", interrupted === "hidden" ? "Return to this page to resume." :
                "The source stopped delivering fresh frames.", "error");
        }
        return false;
    }
    wasInterrupted = "";
    if (sourceProblem) {
        status("Source unavailable", sourceProblem, "error");
        return false;
    }
    if (opening) return false;
    if (kind === "camera") sourceStatus("Camera live");
    if (needsModel() && modelState === "error") {
        status("Model unavailable", `${modelProblem} Retry YOLO or explicitly select RGB.`, "error");
        return false;
    }
    if (needsModel() && modelState === "loading") {
        status("Loading YOLO model", "Detection begins after the model is ready.", "idle");
        return false;
    }
    if (workerProblem) {
        status("Monitoring interrupted", `${workerProblem} Restart monitoring to retry.`, "error");
        return false;
    }
    if (kind === "none") {
        status("Monitoring off", "Select a source to begin.", "idle");
        return false;
    }
    if (isMoving() && latest && now - latest.at > Math.max(2000, 3000 / number("frequency"))) {
        latest = null;
        alarm.reset();
        stopTone();
        overlay.clearRect(0, 0, canvas.width, canvas.height);
        for (const key of ["total", "outside", "height", "score", "latency", "rate"]) setText(key, empty);
        chart.add(now, {}, null);
    }
    if (!latest || !latest.alert) {
        status(job ? "Waiting for a fresh result" : "Waiting for a frame", "Monitoring state is unknown.", "idle");
    } else if (latest.alert.active) {
        status("Alarm active", audio?.state === "running" ? "Outside area exceeded the threshold for the configured duration." :
            "Audio is unavailable. Tap Test alarm to enable sound.", "error");
    } else {
        const context = kind === "image" ? "Local image analysis." :
            kind === "video" && video.paused ? "Local video paused." :
                kind === "video" ? "Local video test." : "Monitoring active.";
        if (latest.alert.exceeded) status("Visual limit exceeded", context, "warn");
        else if (!latest.metrics.total) status("No flames detected", context, "idle");
        else status("No visual limit exceeded", context, "good");
    }
    return true;
}

function tick() {
    const now = performance.now();
    if (!document.hidden && kind !== "image" && video.readyState >= 2 && !hasFrameCallback &&
        video.currentTime !== frameTime) {
        frameTime = video.currentTime;
        lastFrame = now;
        frameSequence++;
    }
    if (modelState === "loading" && now - modelStarted > 90_000) {
        workerFailure("Model loading timed out.", true);
    }
    if (job && now - job.started > WORKER_TIMEOUT) workerFailure("Frame processing timed out.");
    if (now - lastChartRender > 500) {
        chart.draw(now);
        lastChartRender = now;
    }
    if (!displayStatus(now) || job || now - lastRequested < 1000 / number("frequency")) return;
    const source = kind === "image" ? image : video;
    const ready = kind === "image" ? image.complete && image.naturalWidth : video.readyState >= 2 && !video.seeking;
    if (!ready || (!refreshStill && (!isMoving() || frameSequence === lastIdentity))) return;
    const [width, height] = frameSize(source.videoWidth ?? source.naturalWidth, source.videoHeight ?? source.naturalHeight);
    if (frame.width !== width || frame.height !== height) {
        frame.width = width;
        frame.height = height;
    }
    try {
        ensureWorker();
        capture.drawImage(source, 0, 0, width, height);
        const buffer = capture.getImageData(0, 0, width, height).data.buffer;
        refreshStill = false;
        lastIdentity = frameSequence;
        lastRequested = now;
        job = {id: ++serial, revision, started: now};
        worker.postMessage({type: "frame", id: job.id, mode: mode(), buffer, width,
            height, confidence: number("confidence") / 100}, [buffer]);
    } catch (error) {
        workerFailure(error.message);
    }
}

for (const edge of Object.keys(bounds)) {
    $(edge).addEventListener("input", () => updateBoundary(edge, number(edge)));
    const handle = document.querySelector(`[data-edge="${edge}"]`);
    handle.addEventListener("pointerdown", event => handle.setPointerCapture(event.pointerId));
    handle.addEventListener("pointermove", event => {
        if (!handle.hasPointerCapture(event.pointerId)) return;
        const rect = viewport.getBoundingClientRect();
        const horizontal = edge === "left" || edge === "right";
        const fraction = horizontal ? (event.clientX - rect.left) / rect.width :
            (event.clientY - rect.top) / rect.height;
        updateBoundary(edge, Math.round(fraction * 100));
    });
}

for (const [id, format] of Object.entries({
    threshold: value => `${value.toFixed(1)}%`, persistence: value => `${value.toFixed(1)} s`,
    confidence: value => `${value}%`, frequency: value => `${value} Hz`,
})) {
    $(id).addEventListener("input", () => {
        setText(`${id}-value`, format(number(id)));
        chart.setThreshold(threshold());
        if (id === "confidence" && needsModel()) resetReadings(true);
        else if (id !== "confidence") resetAlarmSettings();
    });
}

$("mode").addEventListener("change", () => {
    workerProblem = "";
    setText("algorithm", modes[mode()]);
    $("comparison-control").hidden = $("comparison").hidden = $("compare-key").hidden = mode() !== "compare";
    $("retry").hidden = !needsModel() || modelState !== "error";
    resetReadings(true);
    if (needsModel() && modelState === "idle") beginModel();
});
$("retry").addEventListener("click", () => { resetReadings(); beginModel(); });
$("start").addEventListener("click", () => { workerProblem = ""; void startCamera(); });
$("stop").addEventListener("click", resetSource);
$("camera").addEventListener("change", () => { if (kind === "camera") void startCamera(); });
$("test-alarm").addEventListener("click", async () => { await enableAudio(); sound(); });
for (const id of ["show-mask", "comparison-mask"]) {
    $(id).addEventListener("change", () => { if (latest) renderMeasurements(latest); });
}
$("file").addEventListener("change", event => {
    const file = event.target.files[0];
    if (file) {
        workerProblem = "";
        loadFile(file);
    }
    event.target.value = "";
});
image.addEventListener("load", () => {
    if (kind !== "image") return;
    sourceStatus("Local image");
    showPreview(image, image.naturalWidth, image.naturalHeight);
});
image.addEventListener("error", failFile);
video.addEventListener("error", failFile);
video.addEventListener("loadedmetadata", () => {
    if (kind !== "video") return;
    sourceStatus("Local video");
    showPreview(video, video.videoWidth, video.videoHeight);
    $("playback").hidden = false;
    observeVideo(sourceId);
});
video.addEventListener("resize", () => {
    if ((kind === "camera" && !opening) || kind === "video") showPreview(video, video.videoWidth, video.videoHeight);
});

function durationLabel(seconds) {
    const time = Math.max(0, Math.floor(seconds || 0));
    return `${Math.floor(time / 60)}:${String(time % 60).padStart(2, "0")}`;
}

function updatePlayback() {
    if (kind !== "video") return;
    const duration = Number.isFinite(video.duration) ? video.duration : 0;
    $("seek").max = duration;
    $("seek").disabled = !duration;
    $("seek").value = video.currentTime;
    setText("time", `${durationLabel(video.currentTime)} / ${durationLabel(duration)}`);
    setText("play", video.paused ? "Play video" : "Pause video");
}

async function playVideo() {
    try {
        await video.play();
        lastFrame = performance.now();
    } catch (error) {
        if (kind !== "video" || error.name === "AbortError") return;
        sourceProblem = `The browser could not play this file. ${error.message}`;
        resetReadings();
    }
}

for (const event of ["loadedmetadata", "durationchange", "timeupdate", "play", "pause", "ended"]) {
    video.addEventListener(event, updatePlayback);
}
video.addEventListener("pause", () => {
    if (kind === "video") {
        revision++;
        refreshStill = true;
    }
});
video.addEventListener("seeked", () => {
    if (kind === "video") {
        lastFrame = performance.now();
        resetReadings(true);
    }
});
video.addEventListener("seeking", () => { if (kind === "video") resetReadings(true); });
$("play").addEventListener("click", () => { if (video.paused) void playVideo(); else video.pause(); });
$("replay").addEventListener("click", () => { video.currentTime = 0; resetReadings(true); void playVideo(); });
$("seek").addEventListener("change", () => { video.currentTime = number("seek"); });

document.addEventListener("visibilitychange", () => {
    if (kind === "none") return;
    resetReadings();
    if (!document.hidden) lastFrame = performance.now();
    displayStatus(performance.now());
});
window.addEventListener("pagehide", () => {
    resetSource();
    terminateWorker();
    setModel("idle", "Not loaded");
});
window.addEventListener("pageshow", () => {
    if (needsModel() && modelState === "idle") beginModel();
});
navigator.mediaDevices?.addEventListener("devicechange", discoverCameras);
void discoverCameras();
window.addEventListener("resize", () => chart.draw(performance.now()));
setInterval(tick, 65);
