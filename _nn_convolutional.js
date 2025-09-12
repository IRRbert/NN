import { Neuron } from './_neuron.js';

export class NN_Convolutional {
  constructor(denseLayerSizes, { convLayers }, fillType = 'random') {
    this.layers = []; // Will hold all layers: conv and dense
    this.denseLayerSizes = denseLayerSizes;
    this.convLayersConfig = convLayers;
    this.filters = []; // Array of arrays of filters

    const fillValue = (fillType === 'random') ? () => Math.random() * 0.5 - 0.25 : () => 0;

    // --- Build Convolutional Layers ---
    for (let i = 0; i < convLayers.length; i++) {
        const config = convLayers[i];
        const layer = [];
        const layerFilters = [];
        const filterDim = config.filterSize * 2 + 1;
        const outDim = Math.floor((config.inputResolution - filterDim) / config.stride) + 1;

        // Initialize filters for this layer
        for (let f = 0; f < config.filterCount; f++) {
            const weights = [];
            // Each filter must have weights for each input feature map
            for (let j = 0; j < filterDim * filterDim * config.inputFilterCount; j++) {
                weights.push(fillValue());
            }
            layerFilters.push({ weights, bias: fillValue() });
        }
        this.filters.push(layerFilters);

        // Create neurons for this layer
        for (let f = 0; f < config.filterCount; f++) {
            for (let y = 0; y < outDim; y++) {
                for (let x = 0; x < outDim; x++) {
                    const inputIndices = [];
                    const startY = y * config.stride;
                    const startX = x * config.stride;

                    for (let inputMap = 0; inputMap < config.inputFilterCount; inputMap++) {
                         for (let fy = 0; fy < filterDim; fy++) {
                            for (let fx = 0; fx < filterDim; fx++) {
                                const inputY = startY + fy;
                                const inputX = startX + fx;
                                const indexInMap = inputY * config.inputResolution + inputX;
                                const finalIndex = (inputMap * config.inputResolution * config.inputResolution) + indexInMap;
                                inputIndices.push(finalIndex);
                            }
                        }
                    }
                    
                    const neuron = new Neuron(inputIndices.length, inputIndices, 'zero'); // Use 'zero' as weights are shared
                    neuron.weights = this.filters[i][f].weights; // Shared weights
                    neuron.bias = this.filters[i][f].bias;     // Shared bias
                    neuron.convLayerIndex = i;
                    neuron.filterIndex = f;
                    layer.push(neuron);
                }
            }
        }
        this.layers.push(layer);
    }
    
    // --- Build Dense Layers ---
    for (let i = 1; i < denseLayerSizes.length; i++) {
      const layer = [];
      const numNeurons = denseLayerSizes[i];
      const prevLayerSize = denseLayerSizes[i - 1];
      
      for (let j = 0; j < numNeurons; j++) {
          layer.push(new Neuron(prevLayerSize, null, fillType));
      }
      this.layers.push(layer);
    }
  }

  addOutputNeuron(fillType = 'random') {
    if (this.layers.length === 0) return;
    const lastLayer = this.layers[this.layers.length - 1];
    if (lastLayer.length === 0 || lastLayer[0].convLayerIndex !== undefined) return;

    const prevLayerSize = this.denseLayerSizes[this.denseLayerSizes.length - 2];
    if (prevLayerSize === undefined) return;
    
    lastLayer.push(new Neuron(prevLayerSize, null, fillType));
    this.denseLayerSizes[this.denseLayerSizes.length - 1]++;
  }

  feedforward(givenInputs) {
    let outputs = [...givenInputs];
    for (const layer of this.layers) {
      const nextOutputs = [];
      for (const neuron of layer) {
        if (neuron.convLayerIndex !== undefined) {
            neuron.bias = this.filters[neuron.convLayerIndex][neuron.filterIndex].bias;
        }
        nextOutputs.push(neuron.feedforward(outputs));
      }
      outputs = nextOutputs;
    }
    return outputs;
  }
  
  train(givenInputs, targets, learningRate) {
    // --- Forward Pass ---
    const allOutputs = [givenInputs];
    let currentOutputs = [...givenInputs];
    for (const layer of this.layers) {
        const layerOutputs = [];
        for (const neuron of layer) {
            if (neuron.convLayerIndex !== undefined) {
                // Ensure neurons use the latest shared bias during forward pass
                neuron.bias = this.filters[neuron.convLayerIndex][neuron.filterIndex].bias;
            }
            layerOutputs.push(neuron.feedforward(currentOutputs));
        }
        allOutputs.push(layerOutputs);
        currentOutputs = layerOutputs;
    }

    // --- Backward Pass (Calculate Deltas) ---
    for (let i = this.layers.length - 1; i >= 0; i--) {
        const currentLayer = this.layers[i];
        const currentLayerOutputs = allOutputs[i+1];

        for(let j = 0; j < currentLayer.length; j++) {
            const neuron = currentLayer[j];
            const output = currentLayerOutputs[j];
            let error = 0;

            if (i === this.layers.length - 1) { // Output layer
                error = (targets[j] !== undefined ? targets[j] : 0) - output;
            } else { // Hidden (dense or conv) layers
                const nextLayer = this.layers[i+1];
                for(let k = 0; k < nextLayer.length; k++) {
                   const nextNeuron = nextLayer[k];
                   if (nextNeuron.inputIndices) { // Sparsely connected (like conv layers)
                       const weightIndex = nextNeuron.inputIndices.indexOf(j);
                       if (weightIndex !== -1) {
                           error += nextNeuron.weights[weightIndex] * nextNeuron.delta;
                       }
                   } else { // Densely connected
                       error += nextNeuron.weights[j] * nextNeuron.delta;
                   }
                }
            }
            neuron.delta = error * (output * (1 - output));
        }
    }
    
    // --- Update Weights and Biases ---
    for(let i = 0; i < this.layers.length; i++) {
        const inputsToLayer = allOutputs[i];
        const currentLayer = this.layers[i];
        
        // Check if it's a convolutional layer
        if (currentLayer.length > 0 && currentLayer[0].convLayerIndex !== undefined) {
            const convLayerIndex = currentLayer[0].convLayerIndex;
            const filterWeightGradients = this.filters[convLayerIndex].map(f => Array(f.weights.length).fill(0));
            const filterBiasGradients = this.filters[convLayerIndex].map(() => 0);

            for (const neuron of currentLayer) {
                const delta = neuron.delta;
                const fIndex = neuron.filterIndex;
                filterBiasGradients[fIndex] += delta;
                
                for (let k = 0; k < neuron.inputIndices.length; k++) {
                    const inputIndex = neuron.inputIndices[k];
                    if (inputsToLayer[inputIndex] !== undefined) {
                        filterWeightGradients[fIndex][k] += delta * inputsToLayer[inputIndex];
                    }
                }
            }
            
            for(let f = 0; f < this.filters[convLayerIndex].length; f++) {
                this.filters[convLayerIndex][f].bias += learningRate * filterBiasGradients[f];
                for(let k = 0; k < this.filters[convLayerIndex][f].weights.length; k++) {
                    this.filters[convLayerIndex][f].weights[k] += learningRate * filterWeightGradients[f][k];
                }
            }
        } else { // It's a dense layer
            for(const neuron of currentLayer) {
                const delta = neuron.delta;
                for(let k = 0; k < neuron.weights.length; k++) {
                     if(inputsToLayer[k] !== undefined) {
                        neuron.weights[k] += learningRate * delta * inputsToLayer[k];
                     }
                }
                neuron.bias += learningRate * delta;
            }
        }
    }
  }
}
