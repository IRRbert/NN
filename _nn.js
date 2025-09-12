import { Neuron } from './_neuron.js';

export class NN_Backpropagation {
  constructor(layerSizes, neighborDistance = 1, fillType = 'random') {
    this.layers = [];
    this.layerSizes = layerSizes;
    this.checkerboardMap = null; // Will store mapping for visualization
    this.neighborDistance = neighborDistance;

    for (let i = 1; i < layerSizes.length; i++) {
      const layer = [];
      const numNeurons = layerSizes[i];
      const prevLayerSize = layerSizes[i - 1];
      const isOutputLayer = (i === layerSizes.length - 1);

      // First hidden layer: Special checkerboard-sampled local layer
      if (i === 1 && !isOutputLayer && numNeurons === Math.floor(prevLayerSize / 2)) {
          const inputDim = Math.sqrt(prevLayerSize);
          if (Number.isInteger(inputDim)) {
              this.checkerboardMap = [];
              for (let j = 0; j < prevLayerSize; j++) {
                  const x = j % inputDim;
                  const y = Math.floor(j / inputDim);
                  if ((x + y) % 2 === 0) {
                      const neighborIndices = this.getPixelNeighbors(j, inputDim, inputDim, this.neighborDistance);
                      layer.push(new Neuron(neighborIndices.length, neighborIndices, fillType));
                      this.checkerboardMap.push(j);
                  }
              }
          }
      }
      // Deeper hidden layers: Also locally connected
      else if (!isOutputLayer) {
          const prevLayerDims = this.getGridDimensions(prevLayerSize);
          const currentLayerDims = this.getGridDimensions(numNeurons);
          
          for (let j = 0; j < numNeurons; j++) {
              const currentCol = j % currentLayerDims.cols;
              const currentRow = Math.floor(j / currentLayerDims.cols);
              
              const targetCol = Math.round(currentCol * (prevLayerDims.cols - 1) / (currentLayerDims.cols > 1 ? currentLayerDims.cols - 1 : 1));
              const targetRow = Math.round(currentRow * (prevLayerDims.rows - 1) / (currentLayerDims.rows > 1 ? currentLayerDims.rows - 1 : 1));

              const centerIndexInPrevLayer = targetRow * prevLayerDims.cols + targetCol;
              const neighborIndices = this.getPixelNeighbors(centerIndexInPrevLayer, prevLayerDims.cols, prevLayerDims.rows, this.neighborDistance);
              
              layer.push(new Neuron(neighborIndices.length, neighborIndices, fillType));
          }
      }
      // Output Layer: Fully connected
      else { 
        for (let j = 0; j < numNeurons; j++) {
            layer.push(new Neuron(prevLayerSize, null, fillType));
        }
      }
      this.layers.push(layer);
    }
  }

  addOutputNeuron(fillType = 'random') {
    const prevLayerSize = this.layerSizes[this.layerSizes.length - 2];
    if (prevLayerSize === undefined) {
      console.error("Cannot add output neuron without a preceding layer.");
      return;
    }
    const outputLayer = this.layers[this.layers.length - 1];
    outputLayer.push(new Neuron(prevLayerSize, null, fillType));
    this.layerSizes[this.layerSizes.length - 1]++;
  }

  getGridDimensions(neuronCount) {
    if (neuronCount <= 0) return { rows: 0, cols: 0 };
    let cols = Math.ceil(Math.sqrt(neuronCount));
    while (neuronCount % cols !== 0 && cols < neuronCount) {
        cols++;
    }
    const rows = neuronCount / cols;
    return (rows > cols) ? { rows: cols, cols: rows } : { rows, cols };
  }
  
  getPixelNeighbors(pixelIndex, inputCols, inputRows = inputCols, neighborDistance = 1) {
      const indices = [];
      const x = pixelIndex % inputCols;
      const y = Math.floor(pixelIndex / inputCols);

      for (let j = -neighborDistance; j <= neighborDistance; j++) {
          for (let i = -neighborDistance; i <= neighborDistance; i++) {
              const neighborX = x + i;
              const neighborY = y + j;

              if (neighborX >= 0 && neighborX < inputCols && neighborY >= 0 && neighborY < inputRows) {
                  indices.push(neighborY * inputCols + neighborX);
              }
          }
      }
      return indices;
  }

  feedforward(givenInputs) {
    let outputs = [...givenInputs];
    for (const layer of this.layers) {
      const nextOutputs = [];
      for (const neuron of layer) {
        nextOutputs.push(neuron.feedforward(outputs));
      }
      outputs = nextOutputs;
    }
    return outputs;
  }
  
  train(givenInputs, targets, learningRate) {
    const allOutputs = [givenInputs];
    let currentOutputs = [...givenInputs];
    for (const layer of this.layers) {
      const layerOutputs = [];
      for (const neuron of layer) {
        layerOutputs.push(neuron.feedforward(currentOutputs));
      }
      allOutputs.push(layerOutputs);
      currentOutputs = layerOutputs;
    }

    // Calculate deltas
    let lastLayerIndex = this.layers.length - 1;
    for (let i = lastLayerIndex; i >= 0; i--) {
        const currentLayer = this.layers[i];
        const currentLayerOutputs = allOutputs[i+1];
        for(let j=0; j < currentLayer.length; j++) {
            const neuron = currentLayer[j];
            const output = currentLayerOutputs[j];
            let error = 0;
            if (i === lastLayerIndex) { // Output layer
                error = (targets[j] !== undefined ? targets[j] : 0) - output;
            } else { // Hidden layer
                const nextLayer = this.layers[i+1];
                for(let k=0; k < nextLayer.length; k++) {
                   const nextNeuron = nextLayer[k];
                   // Handle both sparse and dense connections from the next layer
                   if (nextNeuron.inputIndices) {
                       const weightIndex = nextNeuron.inputIndices.indexOf(j);
                       if (weightIndex !== -1) {
                           error += nextNeuron.weights[weightIndex] * nextNeuron.delta;
                       }
                   } else {
                       error += nextNeuron.weights[j] * nextNeuron.delta;
                   }
                }
            }
            neuron.delta = error * (output * (1 - output));
        }
    }
    
    // Update weights
    for(let i=0; i < this.layers.length; i++) {
        const inputsToLayer = allOutputs[i];
        for(let j=0; j < this.layers[i].length; j++) {
            const neuron = this.layers[i][j];
            const delta = neuron.delta;
            if (neuron.inputIndices) { // Sparse
                for(let k=0; k < neuron.inputIndices.length; k++) {
                    const inputIndex = neuron.inputIndices[k];
                    if (inputsToLayer[inputIndex] !== undefined) {
                        neuron.weights[k] += learningRate * delta * inputsToLayer[inputIndex];
                    }
                }
            } else { // Dense
                for(let k=0; k < inputsToLayer.length; k++) {
                    neuron.weights[k] += learningRate * delta * inputsToLayer[k];
                }
            }
            neuron.bias += learningRate * delta;
        }
    }
  }
}