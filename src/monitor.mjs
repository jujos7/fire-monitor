export const FRAME_TIMEOUT_MS = 2500;

export function alarmFilter() {
    let filtered = 0;
    let previous = null;
    let since = null;
    return {
        reset() {
            filtered = 0;
            previous = null;
            since = null;
        },
        update(outside, now, threshold, persistence, maximumGap) {
            const gap = previous === null ? 0 : now - previous;
            if (previous === null || gap < 0 || gap > maximumGap) {
                filtered = outside;
                since = null;
            } else {
                const weight = 1 - Math.exp(-gap / 350);
                filtered += weight * (outside - filtered);
            }
            previous = now;
            if (filtered < threshold) since = null;
            else since ??= now;
            return {filtered, exceeded: outside >= threshold,
                active: since !== null && now - since >= persistence};
        },
    };
}

export function frameHealth({now, lastFrame, hidden, running, muted, ended}) {
    if (ended) return "disconnected";
    if (hidden) return "hidden";
    if (running && (muted || now - lastFrame > FRAME_TIMEOUT_MS)) return "interrupted";
    return "available";
}

export function cameraError(error) {
    switch (error.name) {
        case "NotAllowedError":
        case "SecurityError":
            return "Camera permission denied. Allow camera access for this site in your browser and retry.";
        case "NotFoundError":
        case "OverconstrainedError":
            return "Camera unavailable. Pick another camera and retry.";
        case "NotReadableError":
            return "Camera could not start. Close other apps using it and retry.";
        default:
            return `Camera unavailable. ${error.message || "Try opening this page over HTTPS."}`;
    }
}
