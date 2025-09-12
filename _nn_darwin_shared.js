// A neuron in the evolving network.
class EvolvingNeuron {
    constructor(id, layer, bias = (Math.random() * 2 - 1)) {
        this.id = id;
        this.layer = layer; // 0=input, 1..N-1=hidden, N=output
        this.bias = bias;
        this.output = 0; // To store activation during feedforward
    }
}

// Represents a single, complete network with an evolving topology and SHARED hidden layers.
class SharedEvolvingNetwork {
    constructor(inputSize, outputSize, potentialHiddenLayers, fillType = 'random', initialConnectionDensity = 0.1, neighborDistance = 1) {
        this.neurons = new Map(); // Map<neuronId, EvolvingNeuron>
        this.connections = new Map(); // Map<'fromId-toId', Connection>
        
        this.inputSize = inputSize;
        this.outputSize = outputSize;
        this.potentialHiddenLayers = potentialHiddenLayers;
        this.initialConnectionDensity = initialConnectionDensity;
        this.maxNeuronsPerHiddenLayer = this.inputSize;
        this.neighborDistance = neighborDistance;

        const fillValue = (fillType === 'random') ? () => Math.random() * 2 - 1 : () => 0;
        const outputLayerIndex = 1 + this.potentialHiddenLayers;

        // Create the output neurons
        for(let i=0; i < this.outputSize; i++) {
            const outputNeuronId = outputLayerIndex * 1000 + i;
            this.neurons.set(outputNeuronId, new EvolvingNeuron(outputNeuronId, outputLayerIndex, fillValue()));
        }

        // Create initial connections from inputs to outputs
        for (let i = 0; i < this.inputSize; i++) {
            for (let j = 0; j < this.outputSize; j++) {
                if (Math.random() < this.initialConnectionDensity) {
                    const fromId = -(i + 1);
                    const toId = outputLayerIndex * 1000 + j;
                    this.addConnection(fromId, toId, fillValue());
                }
            }
        }
    }
    
    addConnection(fromId, toId, weight) {
        const fromLayer = this.getNeuronLayer(fromId);
        const toLayer = this.getNeuronLayer(toId);
        if (fromLayer >= toLayer) return;

        const key = `${fromId}-${toId}`;
        if (!this.connections.has(key)) {
            this.connections.set(key, { from: fromId, to: toId, weight: weight });
        }
    }

    addOutputNeuron(fillType = 'random') {
        this.outputSize++;
        const fillValue = (fillType === 'random') ? () => Math.random() * 2 - 1 : () => 0;
        const outputLayerIndex = 1 + this.potentialHiddenLayers;
        const newNeuronId = outputLayerIndex * 1000 + (this.outputSize - 1);

        this.neurons.set(newNeuronId, new EvolvingNeuron(newNeuronId, outputLayerIndex, fillValue()));

        // Add connections from inputs
        for (let i = 0; i < this.inputSize; i++) {
            if (Math.random() < this.initialConnectionDensity) {
                this.addConnection(-(i + 1), newNeuronId, fillValue());
            }
        }
        
        // Add connections from existing hidden neurons
        const hiddenNeuronConnectionProb = 0.1; // Make it sparse
        for (const neuron of this.neurons.values()) {
            if (neuron.layer > 0 && neuron.layer < outputLayerIndex) {
                if (Math.random() < hiddenNeuronConnectionProb) {
                   this.addConnection(neuron.id, newNeuronId, fillValue());
                }
            }
        }
    }

    getNeuronLayer(neuronId) {
        if (neuronId < 0) return 0; // Input layer
        return Math.floor(neuronId / 1000);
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
        const neuronOutputs = new Map();
        for (let i = 0; i < givenInputs.length; i++) {
            neuronOutputs.set(-(i + 1), givenInputs[i]);
        }
        
        const maxLayer = 1 + this.potentialHiddenLayers;
        for (let layer = 1; layer <= maxLayer; layer++) {
            for (const neuron of this.neurons.values()) {
                if (neuron.layer === layer) {
                    let sum = neuron.bias;
                    for (const conn of this.connections.values()) {
                        if (conn.to === neuron.id) {
                            const fromOutput = neuronOutputs.get(conn.from) || 0;
                            sum += fromOutput * conn.weight;
                        }
                    }
                    const output = 1 / (1 + Math.exp(-sum));
                    neuron.output = output;
                    neuronOutputs.set(neuron.id, output);
                }
            }
        }
        
        const finalOutputs = [];
        const outputLayerIndex = 1 + this.potentialHiddenLayers;
        for(let i=0; i < this.outputSize; i++) {
            const outputNeuronId = outputLayerIndex * 1000 + i;
            finalOutputs.push(neuronOutputs.get(outputNeuronId) || 0);
        }
        return finalOutputs;
    }

    clone() {
        const newNet = new SharedEvolvingNetwork(this.inputSize, this.outputSize, this.potentialHiddenLayers, 'zero', 0, this.neighborDistance);
        newNet.neurons.clear();
        newNet.connections.clear();

        for(const [id, neuron] of this.neurons.entries()) {
            const newNeuron = new EvolvingNeuron(neuron.id, neuron.layer, neuron.bias);
            newNeuron.output = neuron.output;
            newNet.neurons.set(id, newNeuron);
        }
        for(const [key, conn] of this.connections.entries()) {
            newNet.connections.set(key, {...conn});
        }
        return newNet;
    }

    mutate(mutationRate) {
        const p = mutationRate;

        // Structural Mutations: Add/Remove Neurons
        for (let l = 1; l <= this.potentialHiddenLayers; l++) {
            for (let s = 0; s < this.maxNeuronsPerHiddenLayer; s++) {
                const id = l * 1000 + s;
                const neuronExists = this.neurons.has(id);

                if (neuronExists) {
                    if (Math.random() < p) { // Remove neuron
                        this.neurons.delete(id);
                        const keysToDelete = [];
                        for (const [key, conn] of this.connections.entries()) {
                            if (conn.from === id || conn.to === id) keysToDelete.push(key);
                        }
                        for (const key of keysToDelete) this.connections.delete(key);
                    }
                } else {
                    if (Math.random() < p) { // Add neuron
                        this.neurons.set(id, new EvolvingNeuron(id, l));
                        // Connect from previous layers
                        const prevLayerIndex = l - 1;
                        if (l === 1) { // Special connection logic for the first hidden layer
                            const inputDim = Math.sqrt(this.inputSize);
                            if (Number.isInteger(inputDim)) {
                                const neighborIndices = this.getPixelNeighbors(s, inputDim, inputDim, this.neighborDistance);
                                for (const neighborIndex of neighborIndices) {
                                    this.addConnection(-(neighborIndex + 1), id, Math.random() * 2 - 1);
                                }
                            }
                        } else { // From previous hidden layer
                            for (const prev of this.neurons.values()) {
                                if (prev.layer === prevLayerIndex && Math.random() < p) this.addConnection(prev.id, id, Math.random() * 2 - 1);
                            }
                        }
                        // Connect to subsequent layers
                        for (const target of this.neurons.values()) {
                            if (target.layer > l && Math.random() < p) {
                                this.addConnection(id, target.id, Math.random() * 2 - 1);
                            }
                        }
                    }
                }
            }
        }

        // Structural Mutation: Add new connections randomly
        const addAttempts = Math.max(1, Math.floor(this.neurons.size / 10));
        const allNeuronIds = Array.from(this.neurons.keys());
        const inputIds = Array.from({length: this.inputSize}, (_, i) => -(i+1));
        const allPossibleFromIds = [...inputIds, ...allNeuronIds.filter(id => this.getNeuronLayer(id) < this.potentialHiddenLayers + 1)];

        if (allNeuronIds.length > 0 && allPossibleFromIds.length > 0) {
            for (let i = 0; i < addAttempts; i++) {
                if (Math.random() < p) {
                    const fromId = allPossibleFromIds[Math.floor(Math.random() * allPossibleFromIds.length)];
                    const toId = allNeuronIds[Math.floor(Math.random() * allNeuronIds.length)];

                    if (this.getNeuronLayer(fromId) >= this.getNeuronLayer(toId)) continue;
                    
                    this.addConnection(fromId, toId, (Math.random() * 2 - 1) * 0.5);
                }
            }
        }

        // Parameter Mutations & Connection Removal
        const connectionsToDelete = [];
        for (const [key, conn] of this.connections.entries()) {
            if (Math.random() < p) conn.weight += (Math.random() * 2 - 1) * p * 0.5;
            if (Math.random() < p / 4) connectionsToDelete.push(key);
        }
        for(const key of connectionsToDelete) this.connections.delete(key);

        for (const neuron of this.neurons.values()) {
            if (Math.random() < p) neuron.bias += (Math.random() * 2 - 1) * p * 0.5;
        }

        // Prune disconnected hidden neurons
        let pruned;
        do {
            pruned = false;
            const toDelete = new Set();
            const connectedFrom = new Set(Array.from(this.connections.values()).map(c => c.from));
            const connectedTo = new Set(Array.from(this.connections.values()).map(c => c.to));
            for (const n of this.neurons.values()) {
                if (n.layer > 0 && n.layer <= this.potentialHiddenLayers) {
                    if (!connectedTo.has(n.id) || !connectedFrom.has(n.id)) toDelete.add(n.id);
                }
            }
            if (toDelete.size > 0) {
                pruned = true;
                for (const id of toDelete) this.neurons.delete(id);
                const connsToDelete = [];
                for (const [k, c] of this.connections.entries()) {
                    if (toDelete.has(c.from) || toDelete.has(c.to)) connsToDelete.push(k);
                }
                for (const k of connsToDelete) this.connections.delete(k);
            }
        } while (pruned);
    }
    
    prune() {
        // Remove zero-weight connections
        const epsilon = 1e-9; // Use a small epsilon for float comparison
        const connectionsToDelete = [];
        for (const [key, conn] of this.connections.entries()) {
            if (Math.abs(conn.weight) < epsilon) {
                connectionsToDelete.push(key);
            }
        }
        for (const key of connectionsToDelete) {
            this.connections.delete(key);
        }

        // Prune disconnected neurons (iteratively)
        let pruned;
        do {
            pruned = false;
            const toDelete = new Set();
            const connectedFrom = new Set(Array.from(this.connections.values()).map(c => c.from));
            const connectedTo = new Set(Array.from(this.connections.values()).map(c => c.to));
            for (const n of this.neurons.values()) {
                // Only prune hidden neurons
                if (n.layer > 0 && n.layer <= this.potentialHiddenLayers) {
                    if (!connectedTo.has(n.id) || !connectedFrom.has(n.id)) {
                        toDelete.add(n.id);
                    }
                }
            }
            if (toDelete.size > 0) {
                pruned = true;
                for (const id of toDelete) this.neurons.delete(id);
                const connsToDelete = [];
                for (const [k, c] of this.connections.entries()) {
                    if (toDelete.has(c.from) || toDelete.has(c.to)) connsToDelete.push(k);
                }
                for (const k of connsToDelete) this.connections.delete(k);
            }
        } while (pruned);
    }
}

// Main class for the Genetic Algorithm operating on SharedEvolvingNetwork
export class NN_darwin_shared {
    constructor(architecture, { eliteSize, hiddenLayerCount, fillType, initialConnectionDensity, useDevelopmentAid, minMutationRate, maxMutationRate, neighborDistance }) {
        this.inputSize = architecture[0];
        this.outputSize = architecture[architecture.length - 1];
        this.hiddenLayerCount = hiddenLayerCount;
        this.initialConnectionDensity = initialConnectionDensity;
        this.useDevelopmentAid = useDevelopmentAid || false;
        this.minMutationRate = minMutationRate !== undefined ? minMutationRate : 0.1;
        this.maxMutationRate = maxMutationRate !== undefined ? maxMutationRate : 0.2;
        this.eliteSize = eliteSize;
        this.populationSize = this.eliteSize * 10;
        this.hasStructuralChange = true;
        this.neighborDistance = neighborDistance || 1;
        
        this.population = [];
        for (let i = 0; i < this.populationSize; i++) {
            const network = new SharedEvolvingNetwork(this.inputSize, this.outputSize, this.hiddenLayerCount, fillType, this.initialConnectionDensity, this.neighborDistance);
            this.population.push({ network, fitness: 0 });
        }
        
        this.bestNetwork = {
            network: this.population[0].network.clone(),
            fitness: 0
        };
    }

    feedforwardIndividual(network, inputs) {
        return network.feedforward(inputs);
    }

    calculateFitness(individual, inputs, targets) {
        let correctPredictions = 0;
        for (let i = 0; i < inputs.length; i++) {
            const outputs = this.feedforwardIndividual(individual.network, inputs[i]);
            const predictedIndex = outputs.indexOf(Math.max(...outputs));
            const targetIndex = targets[i].indexOf(1);
            if (predictedIndex === targetIndex) {
                correctPredictions++;
            }
        }
        individual.fitness = (correctPredictions / inputs.length) * 100;
    }

    applyDevelopmentAid(individual, inputs, targets) {
        const MAX_AID_ATTEMPTS = 50;
        const sampleIndex = Math.floor(Math.random() * inputs.length);
        const testInput = inputs[sampleIndex];
        const testTarget = targets[sampleIndex];

        const initialOutputs = this.feedforwardIndividual(individual.network, testInput);
        const initialPredictedIndex = initialOutputs.indexOf(Math.max(...initialOutputs));
        const targetIndex = testTarget.indexOf(1);

        if (initialPredictedIndex !== targetIndex) {
            for (let attempt = 0; attempt < MAX_AID_ATTEMPTS; attempt++) {
                const tempClone = {
                    network: individual.network.clone(),
                    fitness: 0
                };
                
                const mutationRate = this.minMutationRate + Math.random() * (this.maxMutationRate - this.minMutationRate);
                tempClone.network.mutate(mutationRate);

                const newOutputs = this.feedforwardIndividual(tempClone.network, testInput);
                const newPredictedIndex = newOutputs.indexOf(Math.max(...newOutputs));
                
                if (newPredictedIndex === targetIndex) {
                    individual.network = tempClone.network;
                    return;
                }
            }
        }
    }

    evolve(inputs, targets, pruneZeroWeights = false) {
        for (const individual of this.population) {
            this.calculateFitness(individual, inputs, targets);
        }

        this.population.sort((a, b) => b.fitness - a.fitness);
        
        if (this.population[0].fitness >= (this.bestNetwork.fitness || 0)) {
            const oldStructure = JSON.stringify({ n: Array.from(this.bestNetwork.network.neurons.keys()), c: Array.from(this.bestNetwork.network.connections.keys()) });
            this.bestNetwork = {
                network: this.population[0].network.clone(),
                fitness: this.population[0].fitness
            };
            const newStructure = JSON.stringify({ n: Array.from(this.bestNetwork.network.neurons.keys()), c: Array.from(this.bestNetwork.network.connections.keys()) });
            this.hasStructuralChange = (oldStructure !== newStructure);
        } else {
            this.hasStructuralChange = false;
        }

        const nextGeneration = [];
        const elite = this.population.slice(0, this.eliteSize);
        
        for (const eliteIndividual of elite) {
            nextGeneration.push(eliteIndividual);
            
            const copiesPerElite = 9;
            for (let i = 0; i < copiesPerElite; i++) {
                const child = {
                    network: eliteIndividual.network.clone(),
                    fitness: 0
                };
                
                const interpolationFactor = (copiesPerElite > 1) ? i / (copiesPerElite - 1) : 0;
                const mutationRate = this.minMutationRate + (this.maxMutationRate - this.minMutationRate) * interpolationFactor;
                
                child.network.mutate(mutationRate);
                if (pruneZeroWeights) {
                    child.network.prune();
                }
                
                if (this.useDevelopmentAid) {
                    this.applyDevelopmentAid(child, inputs, targets);
                }
                nextGeneration.push(child);
            }
        }
        
        this.population = nextGeneration;
        return { fitness: this.bestNetwork.fitness, structuralChange: this.hasStructuralChange };
    }

    feedforward(givenInputs) {
        return this.feedforwardIndividual(this.bestNetwork.network, givenInputs);
    }
}