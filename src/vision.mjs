export function frameSize(width, height, maxEdge = 320) {
    const scale = Math.min(1, maxEdge / Math.max(width, height));
    return [Math.max(1, Math.round(width * scale)), Math.max(1, Math.round(height * scale))];
}

export function letterbox(width, height, size) {
    const scale = Math.min(size / width, size / height);
    // Python round() uses ties-to-even when sizing the unpadded image.
    const rounded = value => value % 1 === 0.5 ? 2 * Math.round(value / 2 - 0.25) : Math.round(value);
    const contentWidth = Math.max(1, rounded(width * scale));
    const contentHeight = Math.max(1, rounded(height * scale));
    return {
        size, width, height, contentWidth, contentHeight,
        left: Math.floor((size - contentWidth) / 2),
        top: Math.floor((size - contentHeight) / 2),
    };
}

export function prepareTensor(pixels, box, tensor = new Float32Array(box.size ** 2 * 3)) {
    const {size, width, height, contentWidth, contentHeight, left, top} = box;
    const plane = size * size;
    tensor.fill(114 / 255);
    for (let y = 0; y < contentHeight; y++) {
        const sy = Math.max(0, (y + 0.5) * height / contentHeight - 0.5);
        const y0 = Math.floor(sy);
        const y1 = Math.min(y0 + 1, height - 1);
        const dy = sy - y0;
        for (let x = 0; x < contentWidth; x++) {
            const sx = Math.max(0, (x + 0.5) * width / contentWidth - 0.5);
            const x0 = Math.floor(sx);
            const x1 = Math.min(x0 + 1, width - 1);
            const dx = sx - x0;
            const a = (y0 * width + x0) * 4;
            const b = (y0 * width + x1) * 4;
            const c = (y1 * width + x0) * 4;
            const d = (y1 * width + x1) * 4;
            const index = (y + top) * size + x + left;
            for (let channel = 0; channel < 3; channel++) {
                const upper = pixels[a + channel] * (1 - dx) + pixels[b + channel] * dx;
                const lower = pixels[c + channel] * (1 - dx) + pixels[d + channel] * dx;
                tensor[channel * plane + index] = Math.round(upper * (1 - dy) + lower * dy) / 255;
            }
        }
    }
    return tensor;
}

export function rgbMask(pixels, mask = new Uint8Array(pixels.length / 4)) {
    for (let i = 0; i < mask.length; i++) {
        const r = pixels[i * 4];
        const g = pixels[i * 4 + 1];
        const b = pixels[i * 4 + 2];
        mask[i] = r > 150 && g > 65 && r >= g && g > b + 12 && r > b + 35;
    }
    return mask;
}

function intersectionOverUnion(a, b) {
    const overlap = Math.max(0, Math.min(a.x2, b.x2) - Math.max(a.x1, b.x1)) *
        Math.max(0, Math.min(a.y2, b.y2) - Math.max(a.y1, b.y1));
    return overlap / (a.area + b.area - overlap);
}

function detections(predictions, anchors, confidence, iou, maxInstances) {
    const candidates = [];
    for (let index = 0; index < anchors; index++) {
        const score = predictions[4 * anchors + index];
        const x = predictions[index];
        const y = predictions[anchors + index];
        const w = predictions[2 * anchors + index];
        const h = predictions[3 * anchors + index];
        if (!(score > confidence && w > 0 && h > 0) || !Number.isFinite(x + y + w + h)) continue;
        candidates.push({index, score, x1: x - w / 2, x2: x + w / 2,
            y1: y - h / 2, y2: y + h / 2, area: w * h});
    }
    candidates.sort((a, b) => b.score - a.score);
    const selected = [];
    for (const candidate of candidates) {
        if (selected.every(other => intersectionOverUnion(candidate, other) <= iou)) {
            selected.push(candidate);
            if (selected.length >= maxInstances) break;
        }
    }
    return selected;
}

function prototypeLogits(predictions, prototypes, anchors, channels, pw, ph, item, size, logits) {
    const plane = pw * ph;
    const firstX = Math.max(0, Math.ceil(item.x1 * pw / size));
    const lastX = Math.min(pw, Math.ceil(item.x2 * pw / size));
    const firstY = Math.max(0, Math.ceil(item.y1 * ph / size));
    const lastY = Math.min(ph, Math.ceil(item.y2 * ph / size));
    logits.fill(0);
    for (let channel = 0; channel < channels; channel++) {
        const coefficient = predictions[(5 + channel) * anchors + item.index];
        const offset = channel * plane;
        for (let y = firstY; y < lastY; y++) {
            for (let index = y * pw + firstX; index < y * pw + lastX; index++) {
                logits[index] += coefficient * prototypes[offset + index];
            }
        }
    }
}

// Crop per instance in prototype space, interpolate logits at frame pixel centers,
// then threshold at zero (sigmoid > 0.5) and union all instance masks.
export function decodeMasks(prediction, prototype, box, confidence, iou = 0.45, maxInstances = 24) {
    const [, channels, ph, pw] = prototype.dims;
    const [, attributes, anchors] = prediction.dims;
    if (attributes !== channels + 5 || prediction.dims[0] !== 1 || prototype.dims[0] !== 1) {
        throw new Error("Unexpected YOLO segmentation output");
    }
    const selected = detections(prediction.data, anchors, confidence, iou, maxInstances);
    const {width, height, size, left, top, contentWidth, contentHeight} = box;
    const mask = new Uint8Array(width * height);
    if (!selected.length) return {mask, confidence: null, instances: 0};
    const logits = new Float32Array(pw * ph);
    const sourceX = Array.from({length: width}, (_, x) => Math.min(pw - 1,
        Math.max(0, (left + (x + 0.5) * contentWidth / width) * pw / size - 0.5)));
    let best = null;
    let instances = 0;
    for (const item of selected) {
        prototypeLogits(prediction.data, prototype.data, anchors, channels, pw, ph, item, size, logits);
        let visible = false;
        for (let y = 0; y < height; y++) {
            const sy = Math.min(ph - 1, Math.max(0, (top + (y + 0.5) * contentHeight / height) * ph / size - 0.5));
            const y0 = Math.floor(sy);
            const y1 = Math.min(y0 + 1, ph - 1);
            const dy = sy - y0;
            for (let x = 0; x < width; x++) {
                const sx = sourceX[x];
                const x0 = Math.floor(sx);
                const x1 = Math.min(x0 + 1, pw - 1);
                const dx = sx - x0;
                const upper = logits[y0 * pw + x0] * (1 - dx) + logits[y0 * pw + x1] * dx;
                const lower = logits[y1 * pw + x0] * (1 - dx) + logits[y1 * pw + x1] * dx;
                if (upper * (1 - dy) + lower * dy > 0) {
                    mask[y * width + x] = 1;
                    visible = true;
                }
            }
        }
        if (visible) {
            best ??= item.score;
            instances++;
        }
    }
    return {mask, confidence: best, instances};
}

export function measureMask(mask, width, height, region, overlay) {
    const left = width * region.left / 100;
    const right = width * region.right / 100;
    const top = height * region.top / 100;
    const bottom = height * region.bottom / 100;
    let total = 0;
    let outside = 0;
    let highest = height;
    overlay?.fill(0);
    for (let y = 0; y < height; y++) {
        for (let x = 0; x < width; x++) {
            const index = y * width + x;
            if (!mask[index]) continue;
            total++;
            highest = Math.min(highest, y);
            const beyond = y < top || y >= bottom || x < left || x >= right;
            if (beyond) outside++;
            if (overlay) {
                overlay[index * 4] = beyond ? 255 : 48;
                overlay[index * 4 + 1] = beyond ? 55 : 238;
                overlay[index * 4 + 2] = beyond ? 70 : 107;
                overlay[index * 4 + 3] = 170;
            }
        }
    }
    return {total: total * 100 / mask.length, outside: outside * 100 / mask.length,
        height: (height - highest) * 100 / height};
}
