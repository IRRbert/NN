

export class Neuron {
  constructor(inputCount, inputIndices = null, fillType = 'random') {
    this.weights = [];
    this.inputIndices = inputIndices;
    
    const fillValue = (fillType === 'random') ? () => Math.random() * 0.5 - 0.25 : () => 0;

    for (let i = 0; i < inputCount; i++) {
      this.weights.push(fillValue());
    }
    this.bias = fillValue();
    this.output = 0;
    this.delta = 0; // for backpropagation
  }

  static activate(x) {
    return 1 / (1 + Math.exp(-x));
  }

  feedforward(inputs) {
    let sum = this.bias;
    if (this.inputIndices) {
      // For locally connected layers
      for (let i = 0; i < this.inputIndices.length; i++) {
        sum += inputs[this.inputIndices[i]] * this.weights[i];
      }
    } else {
      // For fully connected layers
      for (let i = 0; i < this.weights.length; i++) {
        sum += inputs[i] * this.weights[i];
      }
    }
    this.output = Neuron.activate(sum);
    return this.output;
  }
}