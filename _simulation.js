
export class LetterGenerator {
    constructor(width = 8, height = 8) {
        this.width = width;
        this.height = height;
        this.canvas = document.createElement('canvas');
        this.canvas.width = this.width;
        this.canvas.height = this.height;
        this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    }

    generate(sampleCount = 300, letters = ['A', 'B', 'C', 'D', 'E', 'F'], maxRotationDegrees = 10) {
        const inputs = [];
        const targets = [];
        const labels = letters; // Use passed letters as labels

        // Loop to create balanced samples
        for (let i = 0; i < sampleCount; i++) {
            const letterIndex = i % labels.length;
            const letter = labels[letterIndex];
            
            this.ctx.fillStyle = 'white';
            this.ctx.fillRect(0, 0, this.width, this.height);
            this.ctx.fillStyle = 'black';
            this.ctx.save();

            // Call new drawLetter method
            this.drawLetter(letter, maxRotationDegrees);

            this.ctx.restore();

            const imageData = this.ctx.getImageData(0, 0, this.width, this.height).data;
            const input = [];
            for (let j = 0; j < imageData.length; j += 4) {
                // Use the red channel, normalize to 0 or 1.
                // < 128 means it's black or dark gray, so it's part of the shape.
                input.push(imageData[j] < 128 ? 1 : 0);
            }
            inputs.push(input);

            // Target creation is now dynamic
            const target = Array(labels.length).fill(0);
            target[letterIndex] = 1;
            targets.push(target);
        }

        return { inputs, targets, labels };
    }
    
    drawLetter(letter, maxRotationDegrees) {
        // Random rotation
        const maxRotationRadians = maxRotationDegrees * (Math.PI / 180);
        const angle = this.rand(-maxRotationRadians, maxRotationRadians);
        
        // Random size and position, constrained to stay within bounds
        const fontSize = this.rand(this.width * 0.8, this.width * 1.0); // Adjusted font size for better visibility
        const x = this.width / 2 + this.rand(-this.width * 0.05, this.width * 0.05); // Reduced jitter
        const y = this.height / 2 + this.rand(-this.height * 0.05, this.height * 0.05); // Reduced jitter

        this.ctx.translate(x, y);
        this.ctx.rotate(angle);
        
        this.ctx.font = `bold ${fontSize}px sans-serif`;
        this.ctx.textAlign = 'center';
        this.ctx.textBaseline = 'middle';
        this.ctx.fillText(letter, 0, 0);
    }

    rand(min, max) {
        return Math.random() * (max - min) + min;
    }
}