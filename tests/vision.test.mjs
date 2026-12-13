import test from "node:test";
import assert from "node:assert/strict";
import {decodeMasks, frameSize, letterbox, measureMask, prepareTensor, rgbMask} from "../src/vision.mjs";
import {alarmFilter, cameraError, frameHealth} from "../src/monitor.mjs";

test("letterbox preserves aspect ratio, asymmetric padding and RGB channel order", () => {
    const box = letterbox(2, 1, 4);
    assert.deepEqual(box, {size: 4, width: 2, height: 1, contentWidth: 4, contentHeight: 2, left: 0, top: 1});
    assert.equal(letterbox(2, 8, 10).contentWidth, 2);
    assert.equal(letterbox(2, 8, 10).left, 4);
    assert.deepEqual(frameSize(480, 640), [240, 320]);
    const pixels = Uint8ClampedArray.of(255, 0, 0, 255, 0, 128, 255, 255);
    const normalized = prepareTensor(pixels, box);
    const float = Math.fround;
    assert.deepEqual([...normalized.slice(0, 8)], [
        ...Array(4).fill(float(114 / 255)), 1, float(191 / 255), float(64 / 255), 0,
    ]);
    assert.equal(normalized[16 + 7], float(128 / 255));
    assert.equal(normalized[32 + 7], 1);
});

test("YOLO filters confidence, suppresses overlap, combines prototypes and removes padding", () => {
    const prediction = {dims: [1, 7, 3], data: Float32Array.of(
        2, 2, 2, 2, 2, 2, 4, 4, 4, 4, 4, 4,
        0.9, 0.8, 0.2, 1, -1, 100, -1, 1, 100,
    )};
    const prototype = {dims: [1, 2, 2, 2], data: Float32Array.of(1, -1, 2, -2, 0, 0, 0, 0)};
    const box = letterbox(1, 4, 4);
    const result = decodeMasks(prediction, prototype, box, 0.35);
    assert.equal(result.instances, 1);
    assert.equal(result.confidence, Math.fround(0.9));
    assert.deepEqual([...result.mask], [1, 1, 1, 1]);
    assert.deepEqual([...decodeMasks(prediction, prototype, box, 0.95).mask], [0, 0, 0, 0]);
    assert.deepEqual([...decodeMasks(prediction, prototype, letterbox(4, 2, 4), 0.35).mask],
        [1, 1, 0, 0, 1, 1, 0, 0]);
});

test("RGB thresholds match the legacy detector and region checks all four edges", () => {
    const mask = rgbMask(Uint8ClampedArray.of(151, 66, 53, 255, 150, 100, 0, 255,
        190, 100, 88, 255, 200, 201, 60, 255, 250, 140, 50, 255));
    assert.deepEqual([...mask], [1, 0, 0, 0, 1]);
    const pixels = new Uint8ClampedArray(4 * 4 * 4);
    const detected = new Uint8Array(16);
    for (const index of [1, 4, 5, 6, 7, 13]) detected[index] = 1;
    assert.deepEqual(measureMask(detected, 4, 4, {left: 25, right: 75, top: 25, bottom: 75}, pixels),
        {total: 37.5, outside: 25, height: 100});
    assert.deepEqual([...pixels.slice(5 * 4, 6 * 4)], [48, 238, 107, 170]);
    assert.deepEqual([...pixels.slice(13 * 4, 14 * 4)], [255, 55, 70, 170]);
});

test("alarm filters spikes, requires persistence, handles exact threshold and resets on gaps", () => {
    const filter = alarmFilter();
    const sample = (outside, time) => filter.update(outside, time, 1, 1000, 1500);
    assert.equal(sample(0, 0).active, false);
    assert.deepEqual([sample(3, 100).exceeded, sample(0, 200).active], [true, false]);
    assert.equal(sample(4, 400).active, false);
    assert.equal(sample(4, 1399).active, false);
    assert.equal(sample(4, 1400).active, true);
    assert.equal(sample(4, 3100).active, false);
    filter.reset();
    assert.equal(filter.update(1, 3200, 1, 0, 1500).active, true);
    assert.equal(sample(0, 3600).active, false);
});

test("track end, mute, frame stall and visibility have explicit unhealthy states", () => {
    const state = {now: 3000, lastFrame: 2000, running: true};
    assert.equal(frameHealth(state), "available");
    assert.equal(frameHealth({...state, lastFrame: 0}), "interrupted");
    assert.equal(frameHealth({...state, muted: true}), "interrupted");
    assert.equal(frameHealth({...state, hidden: true}), "hidden");
    assert.equal(frameHealth({...state, ended: true, hidden: true}), "disconnected");
    assert.match(cameraError({name: "NotAllowedError"}), /permission denied/);
});
