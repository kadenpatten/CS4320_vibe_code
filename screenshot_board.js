function captureBoardState() {
    const anchor = document.querySelector("#anchor");

    if (!anchor) {
        throw new Error("Game anchor not found");
    }

    const canvases = [...anchor.querySelectorAll("canvas")];

    if (!canvases.length) {
        throw new Error("No game canvases found");
    }

    const chunks = canvases.map(canvas => {
        const match = canvas.id.match(/^(-?\d+)x(-?\d+)$/);

        if (!match) {
            throw new Error("Unexpected canvas ID: " + canvas.id);
        }

        return {
            canvas,
            x: Number(match[1]),
                                y: Number(match[2])
        };
    });

    const minX = Math.min(...chunks.map(c => c.x));
    const maxX = Math.max(...chunks.map(c => c.x));
    const minY = Math.min(...chunks.map(c => c.y));
    const maxY = Math.max(...chunks.map(c => c.y));

    const output = document.createElement("canvas");

    output.width = (maxX - minX + 1) * 512;
    output.height = (maxY - minY + 1) * 512;

    const ctx = output.getContext("2d");

    for (const chunk of chunks) {
        if (chunk.canvas.width !== 512 ||
            chunk.canvas.height !== 512) {
            throw new Error("Unexpected canvas dimensions");
            }

            ctx.drawImage(
                chunk.canvas,
                (chunk.x - minX) * 512,
                          (chunk.y - minY) * 512
            );
    }

    const metadata = {
        timestamp: new Date().toISOString(),
        chunk_size: 512,
        min_chunk_x: minX,
        max_chunk_x: maxX,
        min_chunk_y: minY,
        max_chunk_y: maxY,
        chunks: chunks.map(c => ({
            id: c.canvas.id,
            x: c.x,
            y: c.y
        })),
        anchor: anchor.getBoundingClientRect().toJSON()
    };

    function download(content, filename, type) {
        const blob = new Blob([content], { type });
        const url = URL.createObjectURL(blob);

        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        link.click();

        setTimeout(() => URL.revokeObjectURL(url), 1000);
    }

    output.toBlob(blob => {
        if (!blob) {
            throw new Error("Failed to export canvas");
        }

        download(blob, "board_capture.png", "image/png");

        download(
            JSON.stringify(metadata, null, 2),
                 "board_capture.json",
                 "application/json"
        );

        console.log("Captured", chunks.length, "chunks");
        console.log("Image dimensions:", output.width, output.height);
        console.log("Metadata:", metadata);
    }, "image/png");
}

captureBoardState();
