export function areaChart(canvas) {
    const context = canvas.getContext("2d");
    const samples = [];
    let threshold = 0.5;

    function draw(now) {
        const width = Math.max(1, canvas.clientWidth);
        const height = Math.max(1, canvas.clientHeight);
        const density = Math.min(2, window.devicePixelRatio || 1);
        if (canvas.width !== width * density || canvas.height !== height * density) {
            canvas.width = width * density;
            canvas.height = height * density;
        }
        context.setTransform(density, 0, 0, density, 0, 0);
        context.clearRect(0, 0, width, height);
        const start = now - 30_000;
        while (samples.length && samples[0].time < start) samples.shift();
        const plotLeft = 45;
        const plotRight = width - 18;
        const plotBottom = height - 23;
        const plotTop = 13;
        const peak = Math.max(1, threshold * 1.15, ...samples.map(sample =>
            Math.max(sample.total ?? 0, sample.rgb ?? 0) * 1.1));
        const ypos = value => plotBottom - (plotBottom - plotTop) * value / peak;
        const xpos = time => plotLeft + (plotRight - plotLeft) * (time - start) / 30_000;
        context.font = "11px system-ui";
        context.textBaseline = "middle";
        context.fillStyle = "#555e59";
        context.strokeStyle = "#dedacf";
        context.lineWidth = 1;
        for (let i = 0; i <= 4; i++) {
            const value = peak * i / 4;
            const y = ypos(value);
            context.fillText(`${value.toFixed(peak < 10 ? 1 : 0)}%`, 5, y);
            context.beginPath();
            context.moveTo(plotLeft, y);
            context.lineTo(plotRight, y);
            context.stroke();
        }
        context.fillText("−30 s", plotLeft, height - 10);
        context.fillText("Now", plotRight - 23, height - 10);
        context.strokeStyle = "#6a5945";
        context.setLineDash([5, 4]);
        context.beginPath();
        context.moveTo(plotLeft, ypos(threshold));
        context.lineTo(plotRight, ypos(threshold));
        context.stroke();
        context.setLineDash([]);
        for (const [key, color] of [["total", "#267960"], ["outside", "#b74a3d"], ["rgb", "#665ab3"]]) {
            context.strokeStyle = color;
            context.lineCap = "round";
            context.lineWidth = 2;
            context.beginPath();
            let previous = false;
            for (const sample of samples) {
                if (sample[key] == null) {
                    previous = false;
                    continue;
                }
                const x = xpos(sample.time);
                const y = ypos(sample[key]);
                if (previous) context.lineTo(x, y);
                else {
                    context.moveTo(x, y);
                    context.lineTo(x + 0.01, y);
                }
                previous = true;
            }
            context.stroke();
        }
    }

    return {
        draw,
        setThreshold(value) { threshold = value; },
        clear() { samples.length = 0; },
        add(time, metrics, rgb) { samples.push({time, ...metrics, rgb}); },
    };
}
